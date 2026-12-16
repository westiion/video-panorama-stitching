"""python -m unittest experiments.test_e5"""
import unittest

import numpy as np

from pipeline.warping import warp
from .E5 import METHODS, classify, coverage


class WarpingTests(unittest.TestCase):
    def test_identity_and_shift(self):
        image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        image[0, 0] = 0
        for dx, dy in ((0, 0), (2, 1)):
            H = np.array([[1., 0, dx], [0, 1, dy], [0, 0, 1]])
            valid = np.zeros((5, 7), bool)
            valid[dy:dy+3, dx:dx+4] = True
            np.testing.assert_array_equal(coverage(image.shape, H, valid.shape)>0, valid)
            for args in METHODS.values():
                out, filled = warp(image, H, valid.shape, *args)
                np.testing.assert_array_equal(filled, valid)
                np.testing.assert_array_equal(out[valid], image.reshape(-1, 3))
                self.assertEqual(classify(valid, filled)[dy, dx], 3)

    def test_integer_magnification(self):
        image = np.array([[0., 30.], [60., 90.]])
        H = np.diag([3., 3., 1.])
        expected = coverage(image.shape, H, (4, 4)) > 0
        self.assertTrue(expected.all())
        for key, args in METHODS.items():
            out, filled = warp(image, H, (4, 4), *args)
            self.assertEqual(np.count_nonzero(classify(expected, filled)==1),
                             12 if key in "AB" else 0)
            if key == "D":
                self.assertAlmostEqual(out[1, 1], 30.)
            if key == "C":
                self.assertEqual(out[1, 1], 0.)

    def test_fractional_splat(self):
        H = np.array([[1.5, 0, .25], [0, 1.5, .25], [0, 0, 1.]])
        image = np.array([[0, 10], [30, 60]])
        expected = coverage(image.shape, H, (3, 3)) > 0
        self.assertEqual(expected.sum(), 1)
        for key, args in METHODS.items():
            out, filled = warp(image, H, (3, 3), *args)
            labels = classify(expected, filled)
            self.assertEqual(labels[1, 1], 1 if key=="A" else 3)
            self.assertEqual((labels==2).sum(), dict(A=4, B=8, C=0, D=0)[key])
            if key in "BD":
                self.assertAlmostEqual(out[1, 1], 25.)
            if key=="C":
                self.assertEqual(out[1, 1], 60.)

    def test_collision_average(self):
        out, _ = warp(np.array([[10., 30.]]), np.diag([.25, 1., 1.]),
                      (1, 1), "forward", "nearest")
        self.assertEqual(out.item(), 20.)
