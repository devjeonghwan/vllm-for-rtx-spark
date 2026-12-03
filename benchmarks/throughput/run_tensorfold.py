"""Use TensorFold's documented token stream with the unmodified README window schedule."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
from threading import local
import urllib.error


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'run.py'
module_spec = importlib.util.spec_from_file_location('readme_throughput', ORIGINAL)
bench = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(bench)
per_request = local()


class Wire:
    def __init__(self):
        self.count = 0
        self.identity = None

    def token_ids(self, event):
        if event.get('object') == 'tensorfold.token.chunk':
            ids = event['token_ids']
            if (type(event.get('version')) is not int or event['version'] != 1
                    or type(event.get('offset')) is not int or event['offset'] != self.count
                    or not isinstance(ids, list) or not ids
                    or any(type(token) is not int or token < 0 for token in ids)):
                raise RuntimeError('Invalid or discontinuous TensorFold token chunk')
            ident = (event.get('id'), event.get('model'))
            if not all(isinstance(part, str) and part for part in ident):
                raise RuntimeError('Missing TensorFold stream ID or model')
            if self.identity is not None and ident != self.identity:
                raise RuntimeError('TensorFold stream ID or model changed')
            self.identity = ident
            self.count += len(ids)
            return ids, False
        for choice in event.get('choices', []):
            if choice.get('index', 0) != 0 or choice.get('token_ids'):
                raise RuntimeError('Expected one text choice with token IDs in separate v1 chunks')
        return [], False


@contextmanager
def wire_adapter():
    standard_body, original_request, original_metrics, original_ids = (
        bench.build_body, bench.request_one, bench.get_metrics, bench.token_ids)

    def make_body(*args):
        body = standard_body(*args)
        body.pop('return_token_ids')
        body['stream_options']['tensorfold_token_stream_version'] = 1
        return body

    def request(*args):
        per_request.wire = Wire()
        try:
            return original_request(*args)
        finally:
            del per_request.wire

    def metrics(base, path):
        try:
            return original_metrics(base, path)
        except urllib.error.HTTPError as error:
            if error.code not in (404, 405, 501):
                raise
            path.write_text(f'# HTTP {error.code}. No vLLM counters were returned.\n', encoding='utf8')
            return {}

    bench.build_body, bench.request_one, bench.get_metrics = make_body, request, metrics
    bench.token_ids = lambda event: per_request.wire.token_ids(event)
    try:
        yield
    finally:
        bench.build_body, bench.request_one = standard_body, original_request
        bench.get_metrics, bench.token_ids = original_metrics, original_ids


def recount(folder):
    report = json.loads((folder / 'result.json').read_text(encoding='utf8'))
    checked = []
    for cell in report['windows']:
        test_dir = Path(cell['result']).parent
        seconds = report['seconds']
        count = 0
        num_requests = 0
        for req in test_dir.glob('lane*-request*'):
            raw_ids, usage = [], None
            for line in (req / 'chunks.jsonl').read_text(encoding='utf8').splitlines():
                receipt = json.loads(line)
                event = receipt['event']
                if event.get('object') == 'tensorfold.token.chunk':
                    if event['version'] != 1 or len(raw_ids) != event['offset']:
                        raise ValueError(f'Independent chunk offset mismatch at {req}')
                    chunk = event['token_ids']
                    raw_ids.extend(chunk)
                    if 0 <= receipt['seconds_from_window'] < seconds:
                        count += len(chunk)
                if event.get('usage') is not None:
                    usage = event['usage']
            stored = json.loads((req / 'token_ids.json').read_text(encoding='utf8'))
            meta = json.loads((req / 'result.json').read_text(encoding='utf8'))
            if raw_ids != stored or not raw_ids or not usage or len(raw_ids) != usage['completion_tokens']:
                raise ValueError(f'Independent final token/usage mismatch at {req}')
            if not meta['received_DONE'] or meta['status'] != 'complete':
                raise ValueError(f'Incomplete native stream at {req}')
            num_requests += 1
        if count != cell['window_token_ids_count'] or num_requests != cell['all_requests_including_tail']:
            raise ValueError(f'Independent strict window recount mismatch at {test_dir}')
        checked.append(dict(workload=cell['workload'], concurrency=cell['concurrency'],
                            repeat=cell['repeat'], tokens=count, requests=num_requests,
                            measured_tok_s=count / seconds))
    return checked


def main(args):
    parsed = bench.parse_args(args)
    if parsed.execute and parsed.output.exists():
        raise ValueError('Destination already exists')
    with wire_adapter():
        status = bench.main(args)
    if parsed.execute and parsed.output.is_dir():
        folder = parsed.output
        (folder / 'executed-tensorfold-adapter.py').write_bytes(Path(__file__).read_bytes())
        output = dict(protocol='TensorFold token stream v1',
                      scope='Same README timed request replacement, clock, EOS drain, prompt bodies and schema auditor.',
                      standard_client_sha256=bench.sha(ORIGINAL), adapter_sha256=bench.sha(__file__),
                      request_metadata='Vendor opt-in replaces return_token_ids. Count only native token-chunk arrivals.',
                      optional_metrics='Absent HTTP 404/405/501 vLLM metrics are archived as unavailable.',
                      client_exit=status, all_valid=False)
        try:
            if status == 0:
                output['windows'] = recount(folder)
                output['all_valid'] = len(output['windows']) == (
                    len(parsed.cases.split(',')) * len(parsed.concurrency.split(',')) * parsed.repeats)
                if not output['all_valid']:
                    raise ValueError('Missing planned strict-window receipts')
        finally:
            bench.write_json(folder / 'vendor-id-recount.json', output)
    return status


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
