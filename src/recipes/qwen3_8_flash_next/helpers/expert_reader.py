"""Read routed expert tensors into a bounded staging area in shard-offset order."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import groupby
import re


EXPERT = re.compile(r"\.mlp\.experts\.\d+\.(?:down|gate|up)_proj\.(?:weight(?:_scale(?:_2|\.nvfp4_csf_(?:fixed|exceptions))?)?|input_scale)$")
FIXED = ".weight_scale.nvfp4_csf_fixed"
EXCEPTIONS = ".weight_scale.nvfp4_csf_exceptions"
STAGING_BYTES = 32 * 1024**2
READ_BYTES = 4 * 1024**2


@dataclass
class Entry:
    name: str
    sources: tuple
    scale_shape: tuple = ()

    def extent(self):
        padding = 7 * len(self.sources)
        scale = self.scale_shape[0] * self.scale_shape[1] if self.scale_shape else 0
        return sum(meta["byte_length"] for meta in self.sources) + padding + scale


def _read_ranges(stream, ranges, storage):
    for offset, dest, size in ranges:
        stream.seek(offset)
        while size:
            count = stream.readinto(storage[dest : dest + size])
            if not count:
                raise EOFError("Original expert payload was truncated")
            dest += count
            size -= count


def _read_batch(checkpoint, batch, arena, device, pool, streams, dtypes):
    import torch

    # Pack plain weights by physical offset. Place compressed inputs behind the
    # decoded outputs so only bytes consumed by the model travel to the device.
    cursor = 0
    ranges = []
    locations = {}
    outputs = {}

    def place_raw(entries):
        nonlocal cursor
        for meta in sorted(entries, key=lambda m: m["byte_offset"]):
            offset = meta["byte_offset"]
            size = meta["byte_length"]
            width = checkpoint._ITEM_BYTES[meta["dtype"]]
            cursor = (cursor + width - 1) & -width
            locations[id(meta)] = cursor
            if size:
                remaining = size
                while remaining:
                    piece = min(remaining, READ_BYTES)
                    begin = size - remaining
                    if (ranges and ranges[-1][0] + ranges[-1][2] == offset + begin
                            and ranges[-1][1] + ranges[-1][2] == cursor + begin
                            and ranges[-1][2] + piece <= READ_BYTES):
                        ranges[-1][2] += piece
                    else:
                        ranges.append([offset + begin, cursor + begin, piece])
                    remaining -= piece
            cursor += size

    place_raw(entry.sources[0] for entry in batch if not entry.scale_shape)
    for entry in batch:
        if entry.scale_shape:
            rows, columns = entry.scale_shape
            outputs[entry.name] = (cursor, rows * columns, torch.float8_e4m3fn, entry.scale_shape)
            cursor += rows * columns
        else:
            meta = entry.sources[0]
            outputs[entry.name] = (locations[id(meta)], meta["byte_length"],
                                   getattr(torch, dtypes[meta["dtype"]]), meta["shape"])
    transfer_bytes = cursor
    place_raw(meta for entry in batch if entry.scale_shape for meta in entry.sources)
    if cursor > arena.numel():
        raise ValueError("Expert batch exceeds the staging budget")
    storage = memoryview(arena.numpy())
    futures = [pool.submit(_read_ranges, stream, ranges[i::len(streams)], storage)
               for i, stream in enumerate(streams) if i < len(ranges)]
    for future in futures:
        future.result()

    for entry in batch:
        if entry.scale_shape:
            inputs = [arena.narrow(0, locations[id(meta)], meta["byte_length"])
                      .view(getattr(torch, dtypes[meta["dtype"]])).reshape(meta["shape"])
                      for meta in entry.sources]
            decoded = checkpoint.decode_scale(*inputs, *entry.scale_shape)
            start, size, _, _ = outputs[entry.name]
            arena.narrow(0, start, size).copy_(decoded.view(torch.uint8).reshape(-1))

    payload = arena[:transfer_bytes].to(device, non_blocking=True, copy=True)
    event = None
    if payload.is_cuda:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(payload.device))
    try:
        for entry in batch:
            start, size, dtype, shape = outputs[entry.name]
            yield entry.name, payload.narrow(0, start, size).view(dtype).reshape(shape)
    finally:
        # The host arena can be refilled as soon as H2D completes. Views yielded
        # above own this batch's device allocation and may outlive the iterator.
        if event is not None:
            event.synchronize()
    stats = checkpoint.stats
    sizes = [m["byte_length"] for e in batch for m in e.sources]
    stats["payload_reads"] += len(sizes)
    stats["payload_bytes"] += sum(sizes)
    stats["maximum_payload_bytes"] = max(stats["maximum_payload_bytes"], max(sizes))
    stats["expert_batches"] = stats.get("expert_batches", 0) + 1
    stats["expert_staged_tensors"] = stats.get("expert_staged_tensors", 0) + len(batch)
    stats["expert_transfer_bytes"] = stats.get("expert_transfer_bytes", 0) + transfer_bytes
    stats["expert_read_ranges"] = stats.get("expert_read_ranges", 0) + len(ranges)


def iterate_experts(checkpoint, path, names, original, device, workers, dtypes):
    """Preserve checkpoint order and bypass staging for PLE and other handlers."""
    import torch

    device = torch.device(device)
    with ExitStack() as stack:
        arena = None
        for expert, group in groupby(names, key=lambda n: bool(EXPERT.search(n))):
            if not expert:
                yield from original(group)
                continue
            if arena is None:
                arena = torch.empty(STAGING_BYTES, dtype=torch.uint8, device="cpu",
                                    pin_memory=device.type == "cuda")
                streams = [stack.enter_context(path.open("rb", buffering=0)) for _ in range(workers)]
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            batch = []
            total = 0
            for name in group:
                if name.endswith(EXCEPTIONS):
                    continue
                if name.endswith(FIXED):
                    prefix = name.removesuffix(FIXED)
                    other = prefix + EXCEPTIONS
                    entry = Entry(prefix + ".weight_scale", (checkpoint.metadata(name),
                                  checkpoint.metadata(other)), checkpoint.scale_shape(prefix))
                    eligible = (checkpoint.path(other) == path and
                                all(m["byte_length"] <= 1024**2 for m in entry.sources))
                else:
                    entry = Entry(name, (checkpoint.metadata(name),))
                    eligible = True
                size = entry.extent()
                if batch and (total + size > STAGING_BYTES or len(batch) >= 256 or not eligible):
                    yield from _read_batch(checkpoint, batch, arena, device, pool, streams, dtypes)
                    batch = []
                    total = 0
                if size > STAGING_BYTES or not eligible:
                    yield from original((name,))
                else:
                    batch.append(entry)
                    total += size
            if batch:
                yield from _read_batch(checkpoint, batch, arena, device, pool, streams, dtypes)
