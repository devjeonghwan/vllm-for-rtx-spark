"""Replay the ordered coding subset with engine and end-to-end request timings."""

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter
from urllib.request import Request, urlopen

CODING_SHA256 = "80be98751c298ae10b1e80e16a027d5f2426f5dfd9aba5939473a22e47087a81"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--allow-wall-only", action="store_true",
                        help="Allow servers without metrics.generation_time_ms and report client wall throughput.")
    args = parser.parse_args()
    source = args.coding.read_bytes()
    if hashlib.sha256(source).hexdigest() != CODING_SHA256:
        raise ValueError(
            "Input digest differs from the pinned prepared coding split. Run prepare_speed.py first."
        )
    rows = json.loads(source)
    turn_count = sum(len(r["turns"]) for r in rows)
    if len(rows) != 80 or turn_count != 89 or len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Expected 80 unique coding conversations and 89 requests")
    settings = {
        "model": args.model,
        "max_tokens": 8192,
        "stream": False,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    args.output.mkdir(exist_ok=False, parents=True)
    raw_dir = args.output / "responses"
    raw_dir.mkdir()
    summary = {
        "started_utc": timestamp(),
        "endpoint": args.endpoint,
        "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "request_settings": settings,
        "warmups": 0,
        "concurrency": 1,
        "status": "running",
        "conversations": [],
    }
    output_summary = args.output / "summary.json"
    save_json(output_summary, summary)
    for idx, sample in enumerate(rows, 1):
        hist, turns = [], []
        for turn_num, user in enumerate(sample["turns"], 1):
            hist.append({"role": "user", "content": user.strip()})
            body = json.dumps({**settings, "messages": hist}, ensure_ascii=False).encode("utf-8")
            req = Request(args.endpoint, data=body, headers={"Content-Type": "application/json"})
            start = perf_counter()
            with urlopen(req, timeout=1200) as response:
                answer = response.read()
            wall = perf_counter() - start
            raw_file = raw_dir / f"{idx:03d}-{turn_num:02d}.json"
            raw_file.write_bytes(answer)
            data = json.loads(answer)
            usage = data["usage"]
            generated = usage["completion_tokens"]
            engine_ms = (data.get("metrics") or {}).get("generation_time_ms")
            if (
                type(generated) is not int
                or not 0 < generated <= 8192
                or wall <= 0
                or (engine_ms is None and not args.allow_wall_only)
                or (engine_ms is not None and
                    (type(engine_ms) not in (int, float) or not math.isfinite(engine_ms) or engine_ms <= 0))
            ):
                raise ValueError(f"Invalid completion token count or decode duration in {raw_file}")
            choice = data["choices"][0]
            if choice["finish_reason"] not in ("stop", "length"):
                raise ValueError(f"Unexpected finish reason in {raw_file}: {choice['finish_reason']}")
            content = choice["message"].get("content")
            if not isinstance(content, str):
                content = choice.get("text") or ""
            hist.append({"role": "assistant", "content": content})
            turns.append(
                {
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": generated,
                    "generation_time_ms": engine_ms,
                    "wall_seconds": wall,
                    "finish_reason": choice["finish_reason"],
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens"
                    ),
                }
            )
        tok = sum(t["completion_tokens"] for t in turns)
        ms = (sum(t["generation_time_ms"] for t in turns)
              if all(t["generation_time_ms"] is not None for t in turns) else None)
        sample_rate = tok / (ms / 1000) if ms is not None else None
        wall_rate = tok / sum(t["wall_seconds"] for t in turns)
        summary["conversations"].append(
            {
                "question_id": sample["question_id"],
                "turns": turns,
                "completion_tokens": tok,
                "generation_time_ms": ms,
                "engine_decode_tok_s": sample_rate,
                "client_wall_tok_s": wall_rate,
            }
        )
        save_json(output_summary, summary)
        engine = f" / {sample_rate:.3f} engine tok/s" if sample_rate is not None else ""
        print(f"{timestamp()}  {idx:2d}/80 {sample['question_id']} {tok} tokens "
              f"{wall_rate:.3f} client tok/s{engine}", flush=True)
    convs = summary["conversations"]
    all_turns = [t for c in convs for t in c["turns"]]
    if len(all_turns) != turn_count:
        raise ValueError("Incomplete coding split")
    summary.update(
        {
            "status": "complete",
            "finished_utc": timestamp(),
            "conversation_count": len(convs),
            "request_count": len(all_turns),
            "mean_client_wall_tok_s": fmean(c["client_wall_tok_s"] for c in convs),
            "mean_engine_decode_tok_s": (fmean(c["engine_decode_tok_s"] for c in convs)
                                         if all(c["engine_decode_tok_s"] is not None for c in convs) else None),
            "total_completion_tokens": sum(t["completion_tokens"] for t in all_turns),
            "total_engine_generation_time_ms": (sum(t["generation_time_ms"] for t in all_turns)
                                                if all(t["generation_time_ms"] is not None for t in all_turns) else None),
            "finish_reasons": dict(Counter(t["finish_reason"] for t in all_turns)),
        }
    )
    save_json(output_summary, summary)
    print(
        f"Completed {len(convs)} conversations, {turn_count} requests, {summary['mean_client_wall_tok_s']:.5f} client tok/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
