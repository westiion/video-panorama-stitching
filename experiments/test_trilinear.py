"""Run with python -m unittest experiments.test_trilinear."""
import unittest
import numpy as np

from pipeline.description import trilinear_histogram, describe
from pipeline.detection import detect


class TestTrilinear(unittest.TestCase):
    def test_weights(self):
        # (x,y)=(3,5) gives fractional cell coordinates (0.375,0.875).
        mag = np.zeros((1, 256))
        mag[0, 5*16+3] = 1
        h = trilinear_histogram(mag, np.full_like(mag, 11.25)).reshape(4,4,8)
        expected = np.einsum("i,j,k->ijk", [.125,.875], [.625,.375], [.75,.25])
        np.testing.assert_allclose(h[:2,:2,:2], expected)
        self.assertEqual(np.count_nonzero(h), 8)
        self.assertEqual(h.sum(), 1)

    def test_wrap_and_edges(self):
        mag = np.eye(256)
        for theta, bins in [(0, {0:1}), (360, {0:1}), (45, {1:1}),
                            (-11.25, {7:.25, 0:.75}), (348.75, {7:.25, 0:.75})]:
            h = trilinear_histogram(mag, np.full_like(mag, theta)).reshape(256,16,8)
            sums = h.sum(axis=1)
            self.assertAlmostEqual(sums[0].sum(), .625**2)
            self.assertAlmostEqual(sums[-1].sum(), .625**2)
            self.assertAlmostEqual(sums[7].sum(), .625)
            unit = np.zeros(8)
            for k, w in bins.items():
                unit[k] = w
            inside = sums.reshape(16,16,8)[2:14,2:14]
            np.testing.assert_allclose(inside, np.broadcast_to(unit, inside.shape))

    def test_v2(self):
        gray = np.random.default_rng(0).integers(0,256,(160,200),dtype=np.uint8)
        raw, p = detect(gray, "sift")
        points, desc = describe(raw, p, scale_adaptive=True, trilinear=True)
        self.assertGreater(len(points), 0)
        self.assertEqual(desc.shape, (len(points),128))
        self.assertTrue(np.isfinite(desc).all())
        np.testing.assert_allclose(np.linalg.norm(desc,axis=1), 1, atol=1e-6)
