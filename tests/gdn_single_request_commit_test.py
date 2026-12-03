"""Check the shipped single-request RecoverSSM branch without loading a GPU."""

import ast
import struct
import unittest
from types import SimpleNamespace as NS

from support import source_path


REL = "vllm/model_executor/layers/mamba/gdn/recoverssm_gdn.py"


def execute(nodes, scope):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), REL, "exec"), scope)


class Value(float):
    def to(self, dtype):
        if dtype == "bf16":
            raw, = struct.unpack("<I", struct.pack("<f", self))
            raw += 0x7fff + ((raw >> 16) & 1)
            return Value(struct.unpack("<f", struct.pack("<I", raw & 0xffff0000))[0])
        return self


class FusedCommitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(source_path(REL).read_text(encoding="utf8"))
        cls.kern = next(n for n in tree.body if getattr(n, "name", None) == "_commit_gdn_state_kernel")
        owner = next(n for n in tree.body if getattr(n, "name", None) == "GDNRecoverSSMCommitContext")
        cls.commit = next(n for n in owner.body if getattr(n, "name", None) == "commit")

    def test_dispatch_keeps_original_two_passes_for_multiple_requests(self):
        policies = [n for n in self.commit.body if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) in ("single", "first_page", "crossing_window")]
        loop = next(n for n in self.commit.body if isinstance(n, ast.For) and ast.unparse(n.target) == "boundary")
        call = next(n for n in ast.walk(loop) if isinstance(n, ast.Call)
                    and ast.unparse(n.func).startswith("_commit_gdn_state_kernel"))
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        result = ast.Expr(value=ast.Call(func=ast.parse("calls.append", mode="eval").body,
                         args=[ast.Tuple(elts=[kwargs["BOUNDARY"], kwargs["SINGLE_REQUEST"]], ctx=ast.Load())], keywords=[]))
        observed_loop = ast.For(target=loop.target, iter=loop.iter, body=[result], orelse=[])
        for enabled in (False, True):
            for batch in (1, 2, 8):
                for align in (False, True):
                    for length in (None, 0, 1, 16, 17, 23, 24, 31, 32, 34):
                        calls = []
                        scope = dict(self=NS(single_request_commit=enabled, spec_query_len=8), batch=batch,
                                     align=align, calls=calls, max_seq_len=length, mamba_block_size=16 if align else None)
                        execute([*policies, observed_loop], scope)
                        single = enabled and batch == 1 and align
                        if single and length in (1, 16):
                            self.assertEqual(calls, [(False, False)])
                        elif single and length in (17, 23, 34):
                            self.assertEqual(calls, [(False, True)])
                        elif align:
                            self.assertEqual(calls, [(False, False), (True, False)])
                        else:
                            self.assertEqual(calls, [(False, False)])

    def test_even_optimistic_short_bound_never_omits_a_distinct_boundary_page(self):
        policy = next(n for n in self.commit.body if isinstance(n, ast.Assign)
                      and ast.unparse(n.targets[0]) == "first_page")
        expr = compile(ast.Expression(policy.value), REL, "eval")
        for size in (8, 16, 31):
            for computed in range(2 * size + 2):
                for scheduled in range(1, 9):
                    for slack in (0, 1, 8):
                        bound = computed + scheduled + slack
                        if not eval(expr, dict(single=True, max_seq_len=bound, mamba_block_size=size)):
                            continue
                        for accepted in range(scheduled + 1):
                            end = computed + accepted
                            next_boundary = (computed // size + 1) * size
                            self.assertTrue(end < next_boundary or (end - 1) // size == next_boundary // size - 1)

    def test_actual_fused_branch_writes_the_same_boundary_page_after_final_store(self):
        branch = next(n for n in self.kern.body if isinstance(n, ast.If) and ast.unparse(n.test) == "SINGLE_REQUEST")
        fold = lambda value, n: Value(value * .7 ** n + .123)
        for dtype in ("bf16", "fp32"):
            for src, final, boundary in [(1, 1, 0), (1, 2, 2), (1, 2, 1), (2, 2, 1), (1, 2, 3)]:
                initial = Value(1.125)
                final_tile = fold(initial, 5).to(dtype)
                pages = {1: Value(-1), 2: Value(-2), 3: Value(-3)}
                pages[src] = initial
                pages[final] = final_tile
                expected = dict(pages)
                if boundary > 0 and boundary != final:
                    expected[boundary] = fold(expected[src], 2).to(dtype)
                tl = NS(int64="i64", float32="fp32", where=lambda pred, a, b: a if pred else b,
                        load=lambda ptr: Value({100: boundary, 101: 2}[ptr]),
                        store=lambda ptr, value, **kw: pages.update({ptr: value}))
                scope = dict(tl=tl, SINGLE_REQUEST=True, src=src, dst_idx=final, s0=initial, final_tile=final_tile,
                             boundary_state_indices_ptr=100, boundary_recovery_lens_ptr=101, pid_b=0,
                             null_block_id=0, state_ptr=0, sbs=1, pid_h=0, stride_state_head=1, sp=0,
                             mask_state=True, state_ref_ptr=NS(dtype=NS(element_ty=dtype)),
                             _fold_gdn_commit_rows=lambda start, rec, length, *rest: fold(start, length),
                             rec_base=0, offs_v=0, offs_k=0, mask_v=True, mask_k=True,
                             stride_replay_pos=1, stride_replay_dim=1, V=1, K=1)
                execute([branch], scope)
                self.assertEqual(pages, expected, (dtype, src, final, boundary))


if __name__ == "__main__":
    unittest.main()
