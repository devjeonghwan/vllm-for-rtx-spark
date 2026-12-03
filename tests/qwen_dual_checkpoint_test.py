"""Check the promoted Qwen cache policy across corrections, continuations and proposer handoffs."""
from array import array
from hashlib import sha256
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark import cache_affinity, chat_boundary, closed_chat, shared_prefix
from _rtx_spark.runtime import qwen_dual_cache


def request(tokens, salt=b"tenant-one"):
    hashes = []
    key = salt
    for offset in range(0, len(tokens) - 15, 16):
        key = sha256(key + array("I", tokens[offset:offset + 16]).tobytes()).digest()
        hashes.append(key)
    return SimpleNamespace(
        block_hashes=hashes, prompt_token_ids=tokens, num_prompt_tokens=len(tokens),
        num_tokens=len(tokens), num_computed_tokens=0, num_preemptions=0,
        sampling_params=SimpleNamespace(n=1, max_tokens=8, prompt_logprobs=None),
        resumable=False, prompt_embeds=None, mm_features=[], lora_request=None,
        kv_transfer_params=None, ec_transfer_params=None, abort_immediately=False,
    )


class DualCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(qwen_dual_cache.configure, qwen_dual_cache.enabled())
        qwen_dual_cache.configure(True)
        self.history = shared_prefix.BranchHistory()
        self.probe = Mock(return_value=((), 512, 0))
        self.scheduler = SimpleNamespace(
            mamba_state_block_size=6912, hash_block_size=16, _shared_branch_history=self.history,
            connector=None, ec_connector=None, scheduler_config=SimpleNamespace(max_num_seqs=16),
            kv_cache_manager=SimpleNamespace(prefix_cache_lookup_enabled=lambda request: True,
                coordinator=SimpleNamespace(find_longest_cache_hit=self.probe)),
        )
        self.engine = SimpleNamespace(scheduler=self.scheduler)

    def test_repeated_prefill_and_shared_branch_need_the_same_hash_namespace(self):
        donor = request([77] * 401 + [78] * 100)
        shared_prefix.mark(self.engine, donor)
        self.assertEqual(donor._shared_branch_tail_alias, 480)
        self.assertFalse(hasattr(donor, "_shared_branch_boundary"))
        sibling = request([77] * 401 + [79] * 100)
        shared_prefix.mark(self.engine, sibling)
        self.assertEqual(sibling._shared_branch_boundary, 384)
        isolated = request(sibling.prompt_token_ids, salt=b"other")
        shared_prefix.mark(self.engine, isolated)
        self.assertFalse(hasattr(isolated, "_shared_branch_boundary"))
        self.engine._cohort_owner = "mtp"
        native = request(donor.prompt_token_ids)
        shared_prefix.mark(self.engine, native)
        self.assertFalse(hasattr(native, "_shared_branch_tail_alias"))

    def test_continuation_fills_empty_page_but_keeps_a_viable_correction_point(self):
        chat = chat_boundary
        suffix = list(chat._GENERATION[0])
        user = [chat._END, chat._NEWLINE, chat._START, chat._USER, chat._NEWLINE]

        def finish(prefix, count, token):
            pad = -(len(prefix) + count + len(suffix)) % 16
            return prefix + [token] * (count + pad) + suffix

        def extend(tokens, count, token):
            return finish(tokens[:-1] + [271, chat._END_THINK, 271, 743] + user, count, token)

        def select(tokens, candidate=None, salt=b"tenant-one"):
            boundary = chat.first_chat_boundary(tokens, 16)
            candidate = boundary if candidate is None else candidate
            return candidate, closed_chat.choose(self.history, request(tokens, salt), 16, 6912, boundary, candidate)

        first = finish([chat._START, chat._SYSTEM, chat._NEWLINE] + [998] * 450 + user, 6176, 809)
        candidate, chosen = select(first)
        self.assertEqual(candidate, chosen)
        second = extend(first, 601, 741)
        expected = ((len(second) - len(suffix) + 1) // 16 - 1) * 16
        candidate, chosen = select(second)
        self.assertLess(candidate, 6912)
        self.assertGreater(expected, 6912)
        self.assertEqual(chosen, expected)
        self.assertEqual(select(extend(second, 180, 821), candidate=7104), (7104, 7104))
        isolated, chosen = select(second, salt=b"another tenant")
        self.assertEqual(isolated, chosen)

    def test_affinity_uses_verified_hit_and_output_budget(self):
        req = request([83] * 1109)
        self.assertTrue(cache_affinity.keep_warm_owner(self.scheduler, req))
        self.probe.assert_called_once_with(req.block_hashes, 1108)
        self.probe.return_value = ((), 0, 1008)
        self.assertFalse(cache_affinity.keep_warm_owner(self.scheduler, req))
        self.probe.reset_mock()
        req.sampling_params.max_tokens = 1024
        self.assertFalse(cache_affinity.keep_warm_owner(self.scheduler, req))
        self.probe.assert_not_called()

    def test_other_profiles_do_not_publish_checkpoints_or_probe_owner(self):
        qwen_dual_cache.configure(False)
        req = request([83] * 1109)
        shared_prefix.mark(self.engine, req)
        self.assertFalse(hasattr(req, "_shared_branch_tail_alias"))
        self.assertFalse(cache_affinity.keep_warm_owner(self.scheduler, req))
        self.probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
