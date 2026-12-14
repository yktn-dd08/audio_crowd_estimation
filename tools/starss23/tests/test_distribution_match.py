import unittest
import numpy as np
from tools.starss23.codex.distribution_match import label_bins, make_profile

class DistributionMatchTests(unittest.TestCase):
    def test_zero_and_bin_boundaries(self):
        np.testing.assert_array_equal(label_bins([0,.1,.2,.20001,.4,.6,.8,1]),[0,1,1,2,2,3,4,5])
        with self.assertRaises(ValueError):label_bins([1.1])

    def test_probabilities_reproduce_reference_histogram(self):
        y=np.array([0,.1,.3,.5,.7,.9])
        p=make_profile(y,[0,0,.3],'dev',smoothing=0)
        weights=np.array(p['item_probabilities'])
        hist=np.bincount(label_bins(y),weights=weights,minlength=6)
        np.testing.assert_allclose(hist,[2/3,0,1/3,0,0,0])
        self.assertAlmostEqual(p['expected_target_mean'],.1)
        self.assertAlmostEqual(p['effective_sample_size'],1.8)
        self.assertEqual(p['weighted_median'],0)

    def test_smoothing_keeps_all_supported_bins(self):
        y=np.array([0,.1,.3,.5,.7,.9])
        p=make_profile(y,[0,0,0],'external',smoothing=.1)
        self.assertTrue(all(v>0 for v in p['item_probabilities']))
        self.assertAlmostEqual(sum(p['item_probabilities']),1)
        self.assertIn('not an independent test',p['interpretation'])

    def test_rejects_unsupported_reference_bins(self):
        with self.assertRaises(ValueError):make_profile([0,.1],[.9],'dev')

    def test_balanced_control_is_uniform_per_scene(self):
        y=np.array([0,0,.1,.3,.3,.3,.5,.7,.9])
        p=make_profile(y,y,'balanced_control')
        np.testing.assert_allclose(p['item_probabilities'],np.full(len(y),1/len(y)))
        self.assertAlmostEqual(p['effective_sample_size'],len(y))
        self.assertNotIn('not an independent test',p['interpretation'])

if __name__=='__main__':unittest.main()
