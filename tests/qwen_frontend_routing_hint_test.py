from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark import frontend_routing_hint as hint


class Parsed(SimpleNamespace):
    pass


def chat(text, **kwargs):
    return Parsed(temperature=1.0, messages=[{"role": "user", "content": text}], **kwargs)


class FrontendRoutingTests(unittest.TestCase):
    def setUp(self):
        self.pending, self.parsed = set(), set()

    def enter(self, parsed, standard=True):
        scope = hint.Scope(self.pending, self.parsed)
        token = hint._scope.set(scope)
        try:
            hint.enter_renderer(parsed, standard_chat_template=standard)
        finally:
            hint._scope.reset(token)
        return scope

    def submit(self, scope, t=1.0):
        engine = SimpleNamespace(sampling_params=SimpleNamespace(temperature=t), abort_immediately=False)
        token = hint._scope.set(scope)
        try:
            hint.before_ipc(engine)
        finally:
            hint._scope.reset(token)
        return engine

    def test_unequal_salts_confirm_overlap_even_for_custom_chat(self):
        a, b = chat("same", cache_salt="tenant-a"), chat("same", cache_salt="tenant-b")
        one = self.enter(a, standard=False)
        two = self.enter(b, standard=False)
        first = self.submit(one)
        self.assertTrue(first.rtx_independent_peers)
        self.assertEqual(first.rtx_frontend_scope % 2, 1)
        self.assertFalse(self.submit(one).rtx_independent_peers)
        self.assertFalse(self.submit(two).rtx_independent_peers)
        self.assertFalse(self.parsed)

    def test_unsalted_plain_chat_and_completion_with_different_early_words(self):
        for a, b in ((chat("Review alpha source."), chat("Review beta source.")),
                     (Parsed(temperature=1., prompt="Check file abc."), Parsed(temperature=1., prompt="Read file abc."))):
            one = self.enter(a)
            two = self.enter(b)
            self.assertTrue(self.submit(one).rtx_independent_peers)
            two.close()

    def test_one_shared_unknown_or_ambiguous_peer_prevents_hint(self):
        shared = "identical text " * 10000
        a, b = chat(shared + "first"), chat("Different text.", cache_salt="other")
        cases = [(chat(shared + "second"), True), (chat("Likely different.", tools=[{}]), True),
                 (chat("Likely different.", chat_template="custom"), True),
                 (chat("Likely different."), False), (chat("Likely different.", truncate_prompt_tokens=32), True),
                 (chat([{"type": "text", "text": "different"}]), True),
                 (chat("Likely different.", chat_template_kwargs={"documents": []}), True),
                 (chat("Different content.", chat_template_kwargs={"cohere_format": "cmd4"}), True)]
        for candidate, standard in cases:
            one = self.enter(a)
            two = self.enter(b)
            other = self.enter(candidate, standard)
            self.assertFalse(self.submit(one).rtx_independent_peers)
            two.close()
            other.close()
        first, second = chat("Code test."), chat("CODE, test!")
        one = self.enter(first)
        self.enter(second)
        self.assertFalse(self.submit(one).rtx_independent_peers)

    def test_greedy_and_disconnected_requests_keep_existing_scope_rules(self):
        a, b = chat("Alpha source."), chat("Beta source.")
        one = self.enter(a)
        other = self.enter(b)
        other.close()
        single = self.submit(one)
        self.assertFalse(single.rtx_independent_peers)
        self.assertEqual(single.rtx_frontend_scope % 2, 0)
        one = self.enter(a)
        self.enter(b)
        greedy = self.submit(one, 0.)
        self.assertFalse(greedy.rtx_independent_peers)
        self.assertEqual(greedy.rtx_frontend_scope % 2, 0)


if __name__ == "__main__":
    unittest.main()
