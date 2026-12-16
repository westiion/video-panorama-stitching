import unittest
from unittest.mock import patch
import numpy as np
from .E8 import P, area, geometry, condition


class GeometryTests(unittest.TestCase):
    def test_identity_and_scale(self):
        self.assertEqual(area(P), 1279 * 719)
        self.assertEqual(geometry(np.eye(3))["stretch"], 1)
        for c in (-1, 1e-15, 100):
            self.assertAlmostEqual(geometry(c*np.diag([2., 2., 1.]))["stretch"], 4)

    def test_pole(self):
        h = np.eye(3)
        h[2, 0] = -1/640
        self.assertTrue(geometry(h)["finite_corners"])
        self.assertIsNone(geometry(h)["stretch"])
        h[2, 0] = -1/1279
        self.assertFalse(geometry(h)["finite_corners"])
        h[2, 0] *= 1-1e-13
        self.assertEqual(geometry(h)["status"], "near_zero")

    @patch("experiments.E8.panorama")
    def test_block_unsafe_canvas(self, render):
        for x, reason in [(0.1, "over_limit"), (1., "unbounded")]:
            h = np.diag([x,x,1.])
            if x == 1:
                h[2,0] = 1/640
            _, result = condition("A", 0, [h]+[np.eye(3)]*7, "test")
            self.assertIn(reason, result["status"])
        render.assert_not_called()
