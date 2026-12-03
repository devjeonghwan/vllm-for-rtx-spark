"""Prepare the pinned SPEED-Bench coding split and restore its ten masked prompts."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pyarrow.parquet as parquet

from run_speed import CODING_SHA256


SPEED = "nvidia/SPEED-Bench/resolve/454f88454792dfa3ccfd7ef15fff248efde44cd1"
CONTESTS = "deepmind/code_contests/resolve/802411c3010cb00d1b05bad57ca77365a3c699d6"
LIVE = "livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
SOURCES = {
    "qualitative.parquet": (
        SPEED + "/qualitative/test-00000-of-00001.parquet",
        "4f76bc45bdffb38712a5c26d7a7c9a9a791484b392a7b64a6ffb9abe48e02e26",
    ),
    "codecontests.parquet": (
        CONTESTS + "/data/test-00000-of-00001-9c49eeff30aacaa8.parquet",
        "aa426cbdb202bf8703b658bcb31fd1878ca7cfd33ca07d3b703dc94ca6a2b651",
    ),
    "test-source.jsonl": (
        LIVE + "/test.jsonl",
        "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f",
    ),
    "test4-source.jsonl": (
        LIVE + "/test4.jsonl",
        "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da",
    ),
    "test6-source.jsonl": (
        LIVE + "/test6.jsonl",
        "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
    ),
}
MASK = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\n"


def verified_file(directory, name):
    url, expected = SOURCES[name]
    path = directory / name
    if path.exists():
        with path.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() == expected:
                return path
        raise ValueError(f"Source digest mismatch in {path}")
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with urlopen("https://huggingface.co/datasets/" + url, timeout=300) as src, pending.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        with pending.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() != expected:
                raise ValueError(f"Download digest mismatch for {name}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, required=True, help="Cache downloaded sources and write coding.json here."
    )
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: verified_file(directory, name) for name in SOURCES}
    rows = [
        r for r in parquet.read_table(paths["qualitative.parquet"]).to_pylist() if r["category"] == "coding"
    ]
    masked = [r for r in rows if r["turns"][0].startswith(MASK)]
    if len(masked) != 10:
        raise ValueError("Expected exactly ten masked coding prompts")
    contests = {
        r["name"]: r["description"]
        for r in parquet.read_table(
            paths["codecontests.parquet"], columns=["name", "description"]
        ).to_pylist()
    }
    needed = {r["src_id"] for r in masked if "livecodebench/" in r["source"]}
    live = {}
    for name, path in paths.items():
        if name.endswith(".jsonl"):
            with path.open("rb") as source:
                for line in source:
                    sample = json.loads(line)
                    if sample["question_id"] in needed:
                        live[sample["question_id"]] = {
                            "question": sample["question_content"],
                            "starter_code": sample["starter_code"],
                        }
    for row in masked:
        key = row["src_id"]
        values = live[key] if "livecodebench/" in row["source"] else {"question": contests[key]}
        row["turns"] = [row["turns"][0].removeprefix(MASK).format(**values)]
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != CODING_SHA256:
        raise ValueError("Prepared coding split differs from the expected snapshot")
    (directory / "coding.json").write_bytes(payload)
    print(f"Prepared 80 conversations and 89 requests in {directory / 'coding.json'}")


if __name__ == "__main__":
    main()
