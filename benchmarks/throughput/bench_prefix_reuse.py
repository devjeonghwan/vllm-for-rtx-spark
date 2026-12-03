"""Stream and score one deterministic prefix-cache quality request."""
import hashlib
import json
import time
import urllib.error
import urllib.request

from run import guided_output_audit


SCHEMA = {"type": "object", "properties": {"code": {"type": "string"}},
          "required": ["code"], "additionalProperties": False}
FORMAT = {"type": "json_schema", "json_schema": {"name": "lookup", "strict": True, "schema": SCHEMA}}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def execute_request(base, model, case, salt):
    body = dict(case["body"], model=model, temperature=0, stream=True,
                stream_options={"include_usage": True}, cache_salt=salt, return_token_ids=True)
    endpoint = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    request = urllib.request.Request(base + endpoint, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    row = {k: case[k] for k in ["group", "role", "wave", "expected_code"]}
    row.update(endpoint=endpoint, body_sha256=digest(case["body"]), start=start, text="", token_ids=[],
               first_text_ms=None, first_ids_ms=None, finish_reason=None, usage=None, received_done=False,
               prompt_token_ids=[])
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                elapsed = (time.perf_counter() - start) * 1000
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    row["received_done"] = True
                    break
                event = json.loads(payload)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                row["completion_id"] = event.get("id")
                if event.get("usage"):
                    row["usage"] = event["usage"]
                if event.get("prompt_token_ids"):
                    row["prompt_token_ids"] = event["prompt_token_ids"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if choice.get("prompt_token_ids"):
                        row["prompt_token_ids"] = choice["prompt_token_ids"]
                    text = choice.get("text") or delta.get("content") or ""
                    ids = choice.get("token_ids") or delta.get("token_ids") or []
                    if ids and row["first_ids_ms"] is None:
                        row["first_ids_ms"] = elapsed
                    if text and row["first_text_ms"] is None:
                        row["first_text_ms"] = elapsed
                    row["text"] += text
                    row["token_ids"].extend(ids)
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
    except urllib.error.HTTPError as issue:
        row["error"] = f"HTTP {issue.code}: {issue.read().decode(errors='replace')[:1200]}"
    except (ValueError, OSError, RuntimeError) as issue:
        row["error"] = repr(issue)
    row["end"] = time.perf_counter()
    row["wall_ms"] = 1000 * (row["end"] - start)
    usage = row["usage"] or {}
    row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    row["count_valid"] = bool(row["received_done"] and row["finish_reason"] and row["token_ids"]
                              and len(row["token_ids"]) == usage.get("completion_tokens")
                              and len(row["prompt_token_ids"]) == usage.get("prompt_tokens")
                              and ("prompt" not in body or row["prompt_token_ids"] == body["prompt"]))
    if case["expected_code"] is not None:
        audit = guided_output_audit(body, row["text"], row["finish_reason"])
        row["schema_pass"] = audit["output_quality_pass"]
        row["answer_pass"] = bool(row["schema_pass"] and json.loads(row["text"]) == {"code": case["expected_code"]})
    return row
