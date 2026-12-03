"""Check six factual lookups with shared, changed and isolated long prompts."""
import argparse
import json
from pathlib import Path
import random
from uuid import uuid4

from bench_prefix_reuse import FORMAT, digest, execute_request
from run import write_json


FIXTURE_SHA256 = "b85328140273ed27d5cc89ab3230617875509a22b76c0f66aa3f0bf678e50fa5"
MODEL = "Qwen/Qwen3.8-Flash-Next"


def archive(changed):
    rng = random.Random(7719025)
    seals, lines = [], []
    for row in range(564):
        seal = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
        if changed and row == 371:
            seal = "MB7D6S"
        seals.append(seal)
        lines.append(f"Gate {row:04d} | rack {rng.randrange(48):02d} | seal {seal} | crates {rng.randrange(50,200)}.")
    if len(set(seals)) != len(seals):
        raise ValueError("Duplicate archive seal")
    return seals, lines


def long_facts_plan():
    plan = []
    for role, row, changed in (("donor", 191, False), ("sibling", 492, False), ("original-reference", 371, False),
                               ("changed", 371, True), ("changed-cold", 371, True), ("restored", 371, False)):
        seals, lines = archive(changed)
        context = ("Harbor inspection register. Return the recorded seal for the requested gate in the code field. "
                   "Match the gate number exactly.\n" + "\n".join(lines))
        body = dict(messages=[{"role": "system", "content": context},
                              {"role": "user", "content": f"Inspection gate {row:04d}. What seal is recorded?"}],
                    max_tokens=40, chat_template_kwargs={"enable_thinking": False}, response_format=FORMAT)
        plan.append(dict(group="long-archive", role=role, wave=None, body=body, expected_code=seals[row]))
    return plan


def check_facts(base, model, directory, cases):
    rows = []
    donors = {}
    salts = {group: uuid4().hex for group in set(r["group"] for r in cases)}
    for case in cases:
        role, group = case["role"], case["group"]
        isolated = role == "changed-cold"
        key = uuid4().hex if isolated else salts[group]
        row = execute_request(base, model, case, key)
        ids = row["prompt_token_ids"]
        parent = donors.setdefault(group, ids)
        common = next((i for i, (a, b) in enumerate(zip(parent, ids)) if a != b), min(len(parent), len(ids)))
        row.update(common_ids_with_donor=common, cache_salt=key)
        write_json(directory / f"{group}-{role}.json", row)
        rows.append(row)
    failures = []
    for row in rows:
        hit, role = row["cached_tokens"], row["role"]
        if (not row["count_valid"] or row.get("answer_pass") is not True or not isinstance(hit, int)
                or role in ("donor", "changed-cold") and hit != 0
                or role == "changed" and hit > row["common_ids_with_donor"]):
            failures.append([row["group"], role])
    return dict(requests=len(rows), correct_answers=sum(r.get("answer_pass") is True for r in rows), failures=failures,
                rows=[{k: r[k] for k in ("group", "role", "expected_code", "text", "cached_tokens", "common_ids_with_donor")}
                      for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("long-facts",))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and not args.output:
        parser.error("--execute requires a new --output directory")
    cases = long_facts_plan()
    fixture_hash = digest(cases)
    if fixture_hash != FIXTURE_SHA256:
        raise ValueError("Long-facts fixture differs from the measured release")
    plan = dict(case=args.case, model=args.model, requests=len(cases), fixture_sha256=fixture_hash)
    print(json.dumps(plan, indent=2))
    if args.execute:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "plan.json", plan)
        result = check_facts(args.base_url.rstrip("/"), args.model, args.output, cases)
        write_json(args.output / "report.json", result)
        if result["failures"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
