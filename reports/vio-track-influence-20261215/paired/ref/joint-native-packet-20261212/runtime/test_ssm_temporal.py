"""CPU-only Mamba prototype checks; no pretrained-student accuracy claims."""
import ast
from pathlib import Path
import re
import unittest
from typing import Callable

import torch
from einops import rearrange, repeat

from ssm_temporal import TemporalSpec, Mamba2Reference, WindowMamba2, make_temporal_student, ssd_recurrence

ROOT = Path(__file__).resolve().parents[2]


def functions(path, names, ns):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def original_former():
    vendor = ROOT / "results/leapvo-runtime-20261108/vendor"
    ns = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, Callable=Callable,
              default=lambda x, fallback: fallback if x is None else x,
              to_2tuple=lambda x: x if isinstance(x, tuple) else (x, x))
    functions(vendor / "blocks.py", ["Mlp", "Attention", "AttnBlock"], ns)
    functions(vendor / "cotracker.py", ["EfficientUpdateFormer", "CrossAttnBlock"], ns)
    # Original default is 48/head at width384. Keep that relationship in the
    # smaller CPU fixture; the actual original Attention class stays unchanged.
    attention = ns["Attention"]
    ns["Attention"] = lambda query_dim, context_dim=None, num_heads=4, **kw: attention(
        query_dim, context_dim, num_heads=num_heads, dim_head=query_dim // num_heads, **kw)
    return ns["EfficientUpdateFormer"](space_depth=1, time_depth=2, input_dim=16,
                                       hidden_size=32, num_heads=4, output_dim=4,
                                       num_virtual_tracks=3).eval()


class TemporalContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)

    def test_ssd_matches_official_chunked_algorithm_and_initial_state(self):
        ns = dict(torch=torch, F=torch.nn.functional, rearrange=rearrange, repeat=repeat)
        functions(ROOT / "results/leapvo-mamba-20261108/vendor/ssd_minimal.py",
                  ["segsum", "ssd_minimal_discrete"], ns)
        x = torch.randn(2, 12, 4, 3, dtype=torch.float64)
        decay = -torch.rand(2, 12, 4, dtype=torch.float64)
        b, c = [torch.randn(2, 12, 2, 5, dtype=torch.float64) for _ in range(2)]
        for state in [None, torch.randn(2, 4, 3, 5, dtype=torch.float64)]:
            actual, final = ssd_recurrence(x, decay, b, c, state)
            expected, last = ns["ssd_minimal_discrete"](
                x, decay, b.repeat_interleave(2, dim=2), c.repeat_interleave(2, dim=2),
                3, None if state is None else state[:, None])
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(final, last, rtol=1e-10, atol=1e-10)

    def test_ssd_gradients(self):
        args = [torch.randn(1, 3, 2, 2, dtype=torch.float64, requires_grad=True),
                (-torch.rand(1, 3, 2, dtype=torch.float64)).requires_grad_(),
                torch.randn(1, 3, 1, 2, dtype=torch.float64, requires_grad=True),
                torch.randn(1, 3, 1, 2, dtype=torch.float64, requires_grad=True)]
        self.assertTrue(torch.autograd.gradcheck(lambda *x: ssd_recurrence(*x)[0], args))

    def test_ssd_chunked_state_carry_matches_full_discrete_inputs(self):
        x = torch.randn(1, 8, 2, 3)
        decay = -torch.rand(1, 8, 2)
        b, c = [torch.randn(1, 8, 1, 4) for _ in range(2)]
        first, state = ssd_recurrence(x[:, :3], decay[:, :3], b[:, :3], c[:, :3])
        last, final = ssd_recurrence(x[:, 3:], decay[:, 3:], b[:, 3:], c[:, 3:], state)
        full, expected_state = ssd_recurrence(x, decay, b, c)
        torch.testing.assert_close(torch.cat([first, last], dim=1), full)
        torch.testing.assert_close(final, expected_state)

    def test_full_reference_is_causal_and_resets_window_state(self):
        mixer = Mamba2Reference(8, TemporalSpec(d_state=3, headdim=4)).eval()
        x = torch.randn(2, 6, 8)
        other = x.clone()
        other[:, 4:] += 20
        torch.testing.assert_close(mixer(x)[:, :4], mixer(other)[:, :4])
        a = mixer(x)
        mixer(other)
        self.assertTrue(torch.equal(a, mixer(x)))

    def test_bidirectional_mixer_can_use_future_tokens(self):
        mixer = WindowMamba2(8, TemporalSpec(d_state=3, headdim=4)).eval()
        x = torch.randn(1, 6, 8)
        other = x.clone()
        other[:, -1] += 10
        self.assertFalse(torch.allclose(mixer(x)[:, 0], mixer(other)[:, 0], atol=1e-8, rtol=1e-8))
        with self.assertRaises(ValueError):
            mixer(x, attn_bias=torch.zeros(1, 1, 6, 6))

    def test_only_temporal_attention_changes_and_teacher_remains_intact(self):
        teacher = original_former()
        x = torch.randn(1, 5, 6, 16)
        before = teacher(x).detach().clone()
        student, info = make_temporal_student(teacher, TemporalSpec(d_state=3, headdim=8))
        self.assertFalse(info["trained"])
        self.assertEqual(info["replaced_layers"], [0, 1])
        output = student(x)
        self.assertEqual(output.shape, (1, 5, 6, 4))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(before, teacher(x)))
        original = teacher.state_dict()
        for name, value in student.state_dict().items():
            if not re.match(r"time_blocks\.\d+\.attn\.", name):
                self.assertTrue(torch.equal(value, original[name]), name)
        for name, parameter in student.named_parameters():
            new = name.startswith("time_blocks.") and ".attn." in name
            self.assertEqual(parameter.requires_grad, new, name)
        output.square().mean().backward()
        self.assertTrue(all(p.grad is None for n, p in student.named_parameters()
                            if not (n.startswith("time_blocks.") and ".attn." in n)))

    def test_joint_point_mixing_remains_permutation_equivariant(self):
        student, _ = make_temporal_student(original_former(), TemporalSpec(d_state=3, headdim=8))
        x = torch.randn(1, 5, 6, 16)
        order = torch.tensor([4, 0, 3, 2, 1])
        actual = student(x[:, order])[:, torch.argsort(order)]
        torch.testing.assert_close(actual, student(x), rtol=2e-5, atol=2e-5)

    def test_small_synthetic_distillation_has_trainable_gradients(self):
        mixer = WindowMamba2(8, TemporalSpec(d_state=3, headdim=4))
        teacher = torch.nn.Linear(8, 8).eval()
        x = torch.randn(3, 6, 8)
        target = teacher(x).detach()
        optimizer = torch.optim.Adam(mixer.parameters(), lr=.01)
        before = (mixer(x) - target).square().mean().item()
        for _ in range(12):
            optimizer.zero_grad()
            loss = (mixer(x) - target).square().mean()
            loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in mixer.parameters()))
            optimizer.step()
        after = (mixer(x) - target).square().mean().item()
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
