"""Check the scheduler boundaries that keep deferred recurrent pages private."""

import ast
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from support import ROOT


def pipeline_type():
    # The policy has no native dependency. Use the maintained class without
    # importing Triton on CPU-only builders.
    source = ROOT / "src/kernels/gdn_history.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef)
               and node.name == "GDNReplayPipeline")
    namespace = {"logger": Mock()}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[cls.name]


class GDNReplayHistoryTests(unittest.TestCase):
    def setUp(self):
        self.owner = pipeline_type()()
        self.owner.groups = [Mock(phase=1), Mock(phase=2)]
        self.owner.requests = frozenset("abcdefgh")
        self.owner.eligible = True
        self.output = SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys("hgfedcba", 4), finished_req_ids=set(),
            preempted_req_ids=set(), scheduled_new_reqs=[], new_block_ids_to_zero=[],
            kv_cache_block_copies=[], scheduled_cached_reqs=SimpleNamespace(
                resumed_req_ids=[], new_block_ids=[None] * 8),
        )

    def test_private_page_reordering_needs_no_early_commit(self):
        self.owner.begin(self.output, False)
        self.assertFalse(self.owner.eligible)
        for group in self.owner.groups:
            group.flush.assert_not_called()
        self.owner.after_forward()
        self.owner.groups[0].clear.assert_not_called()
        self.owner.groups[1].clear.assert_called_once()

    def test_flushes_before_reuse_copy_or_admission(self):
        for name, holder, value in (
            ("copy", self.output, {"kv_cache_block_copies": [(5, 9)]}),
            ("zero", self.output, {"new_block_ids_to_zero": [3]}),
            ("new", self.output, {"scheduled_new_reqs": ["x"]}),
            ("finish", self.output, {"finished_req_ids": {"a"}}),
            ("preempt", self.output, {"preempted_req_ids": {"b"}}),
            ("new pages", self.output.scheduled_cached_reqs, {"new_block_ids": [([12],)]}),
            ("resume", self.output.scheduled_cached_reqs, {"resumed_req_ids": ["a"]}),
            ("membership", self.output, {"num_scheduled_tokens": {"replacement": 4}}),
        ):
            with self.subTest(name=name):
                key, replacement = next(iter(value.items()))
                original = getattr(holder, key)
                setattr(holder, key, replacement)
                self.owner.requests = frozenset("abcdefgh")
                self.owner.begin(self.output, False)
                self.assertEqual(self.owner.requests, frozenset())
                for group in self.owner.groups:
                    group.flush.assert_called_once()
                    group.reset_mock()
                setattr(holder, key, original)
