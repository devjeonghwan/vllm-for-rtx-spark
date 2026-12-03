"""Measure two gradually extended conversations, a late correction and a replacement."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
from uuid import uuid4

from bench_prefix_reuse import execute_request

SEALS = ["A17B42", "C90E16"]
TOOLS = [{"type": "function", "function": {
    "name": "read_ledger", "description": "Read the recorded inventory.",
    "parameters": {"type": "object", "properties": {}},
}}]


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def make_cases(tokenizer):
    def encode(messages):
        result = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=True,
                                               add_generation_prompt=True, enable_thinking=True)
        return result["input_ids"] if hasattr(result, "keys") else result

    rng = random.Random(358829)
    words = "copper willow spruce birch limestone cedar quartz sable amber silver onyx maple".split()

    def inventory(n):
        return "\n".join(f"Bin {i}: " + " ".join(rng.choices(words, k=6)) + "." for i in range(n))

    system = "Read the current inventory seal. Output just its case-sensitive six-character code."
    base = [{"role": "system", "content": system + "\n" + inventory(510)},
            {"role": "user", "content": "Inventory opened. The valid seal is A17B42. Repeat its exact code."}]
    answer = {"role": "assistant", "content": SEALS[0]}
    tool_call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "read_ledger", "arguments": {}}}]}
    first_append = [*base, answer, {"role": "user", "content": "Weekly stock review. Keep A17B42 for this ledger."}]
    confirm = {"role": "user", "content":
               "Read the seal given in the immediately preceding inventory update. Return only its exact current code."}
    for group in ("chat", "tool"):
        messages = [*first_append, tool_call if group == "tool" else answer]
        role = "tool" if group == "tool" else "user"
        inventory_body = inventory(105)
        # Select a prompt ending at the cache hash boundary. Record that
        # selection explicitly so this fixture can distinguish the two policies.
        for count in range(40):
            final = inventory_body + " detail" * count + "\nThe current valid seal is A17B42. Return its exact code."
            donor = [*messages, {"role": role, "content": final}]
            donor_ids = encode(donor)
            if len(donor_ids) % 16 == 0:
                break
        else:
            raise ValueError("Tokenizer did not produce the requested hash-boundary case")
        following = encode([*donor, answer, confirm])
        corrected = deepcopy(donor)
        corrected[-1]["content"] = final.replace("The current valid seal is A17B42", "The current valid seal is C90E16")
        fixed_answer = {"role": "assistant", "content": SEALS[1]}
        replace = [*messages, {"role": role, "content":
                   "Updated inventory: the approved current seal is C90E16. Return only its exact code."}]
        plan = [("seed", encode(base), SEALS[0]), ("append-one", encode(first_append), SEALS[0]),
                ("long-donor", donor_ids, SEALS[0]), ("append-two", following, SEALS[0]),
                ("late-correction", encode(corrected), SEALS[1]),
                ("corrected-append", encode([*corrected, fixed_answer, confirm]), SEALS[1]),
                ("replace-final-message", encode(replace), SEALS[1])]
        assert common_prefix(donor_ids, following) == len(donor_ids) - 1
        assert common_prefix(donor_ids, plan[4][1]) < len(donor_ids) - 16
        assert all(len(ids) > 6000 for _, ids, _ in plan)
        yield group, plan


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3.8-Flash-Next")
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    cases = list(make_cases(AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)))
    args.output.mkdir(parents=True, exist_ok=False)
    invalid = []
    with (args.output / "rows.jsonl").open("x", encoding="utf8") as stream:
        for visit in range(args.repetitions):
            for group, plan in cases:
                salt = uuid4().hex
                prior = []
                for label, ids, code in plan:
                    case = dict(group=group, role=label, wave=None, expected_code=None,
                                body=dict(prompt=ids, max_tokens=32, structured_outputs={"choice": SEALS},
                                          thinking_token_budget=0, skip_special_tokens=False, seed=9953))
                    row = execute_request(args.base_url.rstrip("/"), args.model, case, salt)
                    cap = max((common_prefix(ids, earlier) for earlier in prior), default=0)
                    final = row["text"].rsplit("</think>", 1)[-1]
                    final = final.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                    row.update(shared_cap=cap, expected=code, final_answer=final, answer_pass=final == code,
                               visit=visit)
                    cached = row["cached_tokens"]
                    if not row["count_valid"] or cached is None or cached > cap or not row["answer_pass"]:
                        invalid.append((visit, group, label))
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    stream.flush()
                    print(visit, group, label, cached, round(row["wall_ms"]), row["text"], flush=True)
                    prior.append(ids)
    if invalid:
        raise SystemExit(f"Requests requiring review: {invalid}")


if __name__ == "__main__":
    main()
