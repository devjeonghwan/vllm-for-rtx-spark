"""Exercise Qwen's idle admission and proposer handoff without starting a worker."""

from collections import deque
from pathlib import Path
from queue import Queue
import runpy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, call, patch


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark import dual_cohort, inactive_swa, ingress_handoff


def add(request_id, temperature=0, *, scope=0, structured=False):
    params = NS(temperature=temperature, structured_outputs=object() if structured else None)
    request = NS(request_id=request_id, sampling_params=params, use_structured_output=structured,
                 abort_immediately=False, rtx_frontend_scope=scope)
    return "ADD", (request, 0)


class Engine:
    def __init__(self, owner="dflash"):
        self._cohort_owner = owner
        self.input_queue = Queue()
        self.batch_queue = deque()
        self.scheduler = NS(requests={}, finished_req_ids=set(), deferred_frees=deque(),
                            processed_step_seq=5, num_waiting_for_streaming_input=0,
                            connector=None, ec_connector=None, _cohort_dflash_fields=(False, (), None))
        sched = self.scheduler
        sched.has_unfinished_requests = lambda: bool(sched.requests)
        sched.has_requests = lambda: bool(sched.requests or sched.finished_req_ids)
        sched._drain_deferred_frees = Mock(side_effect=self.drain_completed_fences)
        self.has_work = lambda: bool(self.batch_queue or sched.has_requests())
        self.is_running = lambda: True
        self.model_executor = NS(collective_rpc=Mock(side_effect=[[True], ["dflash"]]))
        self.reset_prefix_cache = Mock(return_value=True)
        self.admissions = []

    def drain_completed_fences(self):
        pending = self.scheduler.deferred_frees
        while pending and pending[0][0] <= self.scheduler.processed_step_seq:
            pending.popleft()

    def _handle_client_request(self, kind, data):
        self.admissions.append(((kind, data), getattr(self, "_cohort_gather_owner", None),
                                getattr(self, "_ingress_typed_ready", False)))

    def dispatch(self, *messages):
        for message in messages[1:]:
            self.input_queue.put(message)
        return ingress_handoff.dispatch(self, messages[0], "ADD", dual_cohort.handle_idle_input)


class DualRoutingTest(unittest.TestCase):
    def test_independent_greedy_sampled_structured_and_mixed_bursts(self):
        for temperatures, structured, owner in (
            ((0, 0), False, "dflash"), ((1, 1), False, "mtp"),
            ((0, 0), True, "mtp"), ((0, 1), False, "mtp"), ((1, 0), False, "mtp"),
        ):
            with self.subTest(temperatures=temperatures, structured=structured):
                engine = Engine()
                first = add("first", temperatures[0], scope=2, structured=structured)
                second = add("second", temperatures[1], scope=4, structured=structured)
                engine.dispatch(first, second)
                self.assertEqual(engine.admissions[0][:2], (first, owner))
                self.assertTrue(all(choice == owner for _, choice, _ in engine.admissions))
                consumed = [message for message, _, _ in engine.admissions]
                self.assertEqual(consumed + list(engine.input_queue.queue), [first, second])

    def test_expanded_outputs_of_one_http_request_count_once(self):
        engine = Engine()
        expanded = [add(f"parent-{n}", 1, scope=6) for n in range(2)]
        engine.dispatch(*expanded)
        self.assertEqual(engine.admissions, [(msg, "dflash", False) for msg in expanded])

    def test_sampled_http_hint_survives_the_fence_and_is_scoped_to_admission(self):
        engine = Engine()
        engine.scheduler.finished_req_ids.add("last")
        msg = add("sampled", 1, scope=3)
        self.assertTrue(engine.dispatch(msg))
        self.assertEqual(engine.admissions, [])
        engine.scheduler.finished_req_ids.clear()
        ingress_handoff.resume(engine, dual_cohort.handle_idle_input)
        self.assertEqual(engine.admissions, [(msg, "mtp", True)])
        self.assertFalse(engine._ingress_typed_ready)

    def test_control_message_stops_gather_without_overtaking_it(self):
        engine = Engine()
        first, cancel, later = add("first", 1), ("ABORT", ["stale"]), add("later", 1)
        engine.dispatch(first, cancel, later)
        self.assertEqual([msg for msg, _, _ in engine.admissions], [first, cancel])
        self.assertEqual(engine.admissions[0][1], "dflash")
        self.assertEqual(engine.input_queue.get_nowait(), later)

    def test_return_from_mtp_after_completed_fence_or_one_cleanup_step(self):
        for completed in (True, False):
            with self.subTest(completed=completed):
                engine = Engine("mtp")
                sched = engine.scheduler
                sched.deferred_frees.append((5 if completed else 6, ["block"]))
                if not completed:
                    engine.batch_queue.append("in-flight step")
                message = add("next")
                held = engine.dispatch(message)
                self.assertEqual(held, not completed)
                if held:
                    self.assertEqual(engine.admissions, [])
                    self.assertEqual(engine._ingress_held, (message, "ADD"))
                    engine.batch_queue.popleft()
                    sched.processed_step_seq += 1
                    ingress_handoff.resume(engine, dual_cohort.handle_idle_input)
                    self.assertIsNone(engine._ingress_held)
                sched._drain_deferred_frees.assert_called_once_with()
                self.assertEqual(engine.admissions, [(message, "dflash", False)])

    def test_unfinished_fence_still_protects_owner_after_one_retry(self):
        engine = Engine("mtp")
        engine.scheduler.finished_req_ids.add("last")
        engine.scheduler.deferred_frees.append((99, ["block"]))
        message = add("next")
        self.assertTrue(engine.dispatch(message))
        engine.scheduler.finished_req_ids.clear()
        ingress_handoff.resume(engine, dual_cohort.handle_idle_input)
        self.assertEqual(engine.admissions, [(message, None, False)])
        self.assertEqual(len(engine.scheduler.deferred_frees), 1)
        engine.scheduler._drain_deferred_frees.assert_not_called()

    def test_future_fence_without_work_admits_immediately_and_keeps_owner(self):
        for completed_prefix in (False, True):
            with self.subTest(completed_prefix=completed_prefix):
                engine = Engine("mtp")
                pending = engine.scheduler.deferred_frees
                if completed_prefix:
                    pending.append((5, ["ready"]))
                pending.append((6, ["in use"]))
                msg = add("next")
                self.assertFalse(engine.dispatch(msg))
                self.assertEqual(engine.admissions, [(msg, None, False)])
                self.assertEqual(list(pending), [(6, ["in use"])])
                self.assertIsNone(getattr(engine, "_ingress_held", None))
                self.assertEqual(engine.scheduler._drain_deferred_frees.call_count, int(completed_prefix))

    def test_live_and_streaming_requests_bypass_switch_and_cleanup(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                engine = Engine("mtp")
                if streaming:
                    engine.scheduler.num_waiting_for_streaming_input = 1
                else:
                    engine.scheduler.requests["live"] = object()
                engine.scheduler.deferred_frees.append((5, ["block"]))
                msg = add("next")
                self.assertFalse(engine.dispatch(msg))
                self.assertEqual(engine.admissions, [(msg, None, False)])
                engine.scheduler._drain_deferred_frees.assert_not_called()

    def test_switch_requires_gpu_drain_and_successful_cache_reset(self):
        for drained, reset in ((False, True), (True, False), (True, True)):
            with self.subTest(drained=drained, reset=reset):
                engine = Engine("mtp")
                engine._cohort_gather_owner = "dflash"
                rpc = engine.model_executor.collective_rpc
                rpc.side_effect = [[drained], ["dflash"]]
                engine.reset_prefix_cache.return_value = reset
                with patch.object(inactive_swa, "core_switch") as switch_cache:
                    dual_cohort.switch_before_admission(engine, add("first")[1][0])
                expected = [call("dual_cohort_drained")]
                if drained:
                    engine.reset_prefix_cache.assert_called_once_with(reset_running_requests=False,
                                                                      reset_connector=False)
                else:
                    engine.reset_prefix_cache.assert_not_called()
                if drained and reset:
                    expected.append(call("dual_cohort_select", args=("dflash",)))
                    switch_cache.assert_called_once_with(engine.scheduler, "dflash")
                    self.assertEqual(engine._cohort_owner, "dflash")
                else:
                    switch_cache.assert_not_called()
                    self.assertEqual(engine._cohort_owner, "mtp")
                self.assertEqual(rpc.call_args_list, expected)
