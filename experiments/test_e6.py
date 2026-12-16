"""python -m unittest experiments.test_e6"""
import unittest
import numpy as np
from pipeline.blending import blend_images, create_alpha_map


class AlphaTests(unittest.TestCase):
    def test_linear_and_hard(self):
        x = np.arange(341)
        left, right = (x<=320)[None], (x>=20)[None]
        a = np.full((1,341,3), 170, np.float32)
        b = np.full_like(a, 50)
        for band in (0,10,50,200,None):
            out, valid, alpha = blend_images(a,b,left,right,band)
            self.assertTrue(valid.all() and alpha.min() == 0 and alpha.max() == 1)
            np.testing.assert_array_equal(out[~right], a[~right])
            np.testing.assert_array_equal(out[~left], b[~left])
            if band == 0:
                self.assertTrue(np.isin(out,[50,170]).all())
                self.assertEqual(alpha[0,170],0)
            else:
                width = band or 300
                lo = 170-width//2
                np.testing.assert_allclose(alpha[0,lo:lo+width+1],np.linspace(1,0,width+1))
                np.testing.assert_array_equal(alpha[0,:lo],1)
                np.testing.assert_array_equal(alpha[0,lo+width:],0)
            same, _, _ = blend_images(a,a,left,right,band)
            np.testing.assert_allclose(same,a,atol=2e-5)

    def test_clipping_and_single_pixel(self):
        a = np.array([[1,1,1,1,0],[1,1,1,0,0]],bool)
        b = np.array([[0,1,1,1,1],[0,0,1,1,1]],bool)
        for width in (10,50,200,None):
            alpha = create_alpha_map(a,b,width)
            np.testing.assert_array_equal(alpha,[[1,1,.5,0,0],[1,1,.5,0,0]])
            np.testing.assert_array_equal(create_alpha_map(b,a,width),1-alpha)
