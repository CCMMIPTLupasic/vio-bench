"""CPU contracts against actual pinned upstream classes; no CUDA/MPS access."""
import ast
import json
from pathlib import Path
import platform
import unittest

import numpy as np
import torch

from runtime_tools import FrameFeatureCache, attention_with_sdpa, superpoint_corners_only

VENDOR = Path(__file__).resolve().parents[2] / "results/leapvo-runtime-20261108/vendor"


def upstream(name, classes):
    tree = ast.parse((VENDOR / name).read_text())
    selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in classes]
    assert {node.name for node in selected} == set(classes)
    ns = dict(torch=torch, nn=torch.nn, np=np, F=torch.nn.functional,
              default=lambda x, fallback: fallback if x is None else x)
    exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), ns)
    return ns


class RuntimeContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)

    def test_cache_overlap_backward_and_startup_duplicates(self):
        encoder = torch.nn.Conv2d(3, 4, 3, padding=1).eval()
        frames = torch.randn(6, 3, 8, 8)
        cache = FrameFeatureCache(capacity=6)
        for ids in ([0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 2, 3], [3, 2, 1, 0], [2, 3, 4, 5]):
            result = cache.encode(encoder, frames[list(ids)], ids, namespace="seq1/fp32/modelA")
            torch.testing.assert_close(result, encoder(frames[list(ids)]), atol=2e-6, rtol=2e-6)
        self.assertEqual(cache.encoded_frames, 6)
        self.assertFalse(result.requires_grad)

    def test_cache_lru_and_batch_larger_than_capacity(self):
        encoder = torch.nn.Conv2d(1, 1, 1).eval()
        frames = torch.randn(4, 1, 2, 2)
        cache = FrameFeatureCache(capacity=2)
        actual = cache.encode(encoder, frames, [0, 1, 2, 3], namespace="A")
        torch.testing.assert_close(actual, encoder(frames))
        self.assertEqual(list(cache.entries), [2, 3])
        self.assertEqual(cache.nbytes, 2 * 4 * 4)
        cache.encode(encoder, frames[[0]], [0], namespace="A")
        self.assertEqual(cache.encoded_frames, 5)

    def test_cache_byte_bound_is_real_allocation(self):
        encoder = torch.nn.Conv2d(1, 2, 1).eval()
        cache = FrameFeatureCache(capacity=20, max_bytes=64)
        cache.encode(encoder, torch.randn(5, 1, 2, 2), range(5), namespace="A")
        self.assertEqual(cache.nbytes, 64)
        for value in cache.entries.values():
            self.assertEqual(value.untyped_storage().nbytes(), value.numel() * value.element_size())
        oversized = FrameFeatureCache(max_bytes=1)
        oversized.encode(encoder, torch.randn(1, 1, 2, 2), [0], namespace="A")
        self.assertEqual(oversized.nbytes, 0)

    def test_cache_sequence_shape_and_precision_invalidation(self):
        encoder = torch.nn.Conv2d(1, 2, 1).eval()
        cache = FrameFeatureCache()
        x = torch.randn(1, 1, 2, 2)
        cache.encode(encoder, x, [0], namespace="A")
        actual = cache.encode(encoder, x + 1, [0], namespace="B")
        torch.testing.assert_close(actual, encoder(x + 1))
        cache.encode(encoder, torch.randn(1, 1, 3, 3), [0], namespace="B")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = cache.encode(encoder, x, [0], namespace="B")
            self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(cache.encoded_frames, 4)
        with torch.no_grad():
            encoder.weight.add_(1)
        actual = cache.encode(encoder, x, [0], namespace="B")
        torch.testing.assert_close(actual, encoder(x))
        self.assertEqual(cache.encoded_frames, 5)

    def test_cache_rejects_training_and_invalid_identity(self):
        cache = FrameFeatureCache()
        encoder = torch.nn.Conv2d(1, 1, 1)
        with self.assertRaises(ValueError):
            cache.encode(encoder, torch.zeros(1, 1, 2, 2), [0], namespace="A")
        with self.assertRaises(ValueError):
            cache.encode(encoder.eval(), torch.zeros(1, 1, 2, 2), [], namespace="A")
        with self.assertRaises(TypeError):
            cache.encode(encoder, torch.zeros(1, 1, 2, 2), [0], namespace=[])

    def test_sdpa_matches_pinned_attention_self_and_cross(self):
        cls = upstream("blocks.py", ["Attention"])["Attention"]
        for dtype, atol in [(torch.float32, 2e-6), (torch.float64, 1e-12)]:
            layer = cls(32, num_heads=4, dim_head=8).eval().to(dtype=dtype)
            x = torch.randn(2, 12, 32, dtype=dtype)
            for context in [None, torch.randn(2, 5, 32, dtype=dtype)]:
                torch.testing.assert_close(attention_with_sdpa(layer, x, context),
                                           layer(x, context), atol=atol, rtol=atol)

    def test_masked_attention_preserves_legacy_finite_all_masked_rows(self):
        cls = upstream("blocks.py", ["Attention"])["Attention"]
        layer = cls(32, num_heads=4, dim_head=8).eval()
        x = torch.randn(2, 6, 32)
        bias = torch.zeros(2, 1, 6, 6)
        bias[:, :, 1, :] = -torch.finfo(x.dtype).max
        bias[:, :, 3, 1:] = -10000.
        self.assertTrue(torch.equal(attention_with_sdpa(layer, x, attn_bias=bias),
                                    layer(x, attn_bias=bias)))

    def test_superpoint_matches_upstream_corners_and_skips_descriptor_head(self):
        ns = upstream("superpoint.py", ["SuperPointNet", "SuperPointFrontend"])
        frontend = ns["SuperPointFrontend"].__new__(ns["SuperPointFrontend"])
        frontend.net = ns["SuperPointNet"]().eval()
        frontend.cuda = False
        frontend.cell = 8
        frontend.nms_dist = 4
        frontend.conf_thresh = .01
        frontend.border_remove = 4
        image = torch.rand(32, 40)
        called = []
        hook = frontend.net.convDa.register_forward_hook(lambda *args: called.append(True))
        with torch.inference_mode():
            expected, _, _ = frontend.run(image.numpy())
        self.assertEqual(len(called), 1)
        called.clear()
        actual = superpoint_corners_only(frontend, image)
        hook.remove()
        self.assertEqual(called, [])
        self.assertGreater(expected.shape[1], 0)
        np.testing.assert_array_equal(actual, expected)
        frontend.conf_thresh = 1.
        self.assertEqual(superpoint_corners_only(frontend, image).shape, (3, 0))


if __name__ == "__main__":
    print("ENVIRONMENT " + json.dumps(dict(torch=torch.__version__, python=platform.python_version(),
                                           machine=platform.machine(), device="CPU only")), flush=True)
    unittest.main(verbosity=2)
