import json,unittest
from pathlib import Path
import numpy as np
from tools.starss23.codex.speed_matched import random_scenes,motion_stats,describe,catalogue
from tools.starss23.codex.experiment import occupancy

class MotionTest(unittest.TestCase):
    def setUp(self):
        self.gait={'step_length_m_q25_q75':[.2,.47]}
        self.cal={'window_speed_means':[.2,.5,.7,.9], 'within_window_speed_sd':.15}
    def test_constant_straight_speed(self):
        t=np.arange(-1,6.001,.1);xy=np.stack([.65*t,np.zeros(len(t))],1)
        d=motion_stats(t,xy)
        np.testing.assert_allclose(d['speed'],.65,atol=1e-12)
        self.assertAlmostEqual(d['straightness'],1)
    def test_deterministic_physical_steps_and_labels(self):
        a=random_scenes(np.random.default_rng(8),40,self.gait,self.cal,[1.07,2.04,.1])
        b=random_scenes(np.random.default_rng(8),40,self.gait,self.cal,[1.07,2.04,.1])
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x['xy'],y['xy'])
            self.assertTrue(.2<=x['foot_step']<=.47)
            self.assertTrue(np.all(np.diff(x['steps_t'])>0))
            arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x['xy'],axis=0),axis=1))]
            np.testing.assert_allclose(np.diff(np.interp(x['steps_t'],x['t'],arc)),x['foot_step'],atol=1e-12)
            for w in (3,5):
                self.assertAlmostEqual(x['target'+str(w)],occupancy(x['t'],x['xy'],(5-w)/2,(5+w)/2))
                self.assertTrue(0<=x['target'+str(w)]<=1)
    def test_policy_and_catalogue(self):
        jobs=catalogue();self.assertEqual(len(jobs),202)
        keys=[]
        for j in jobs:
            self.assertFalse(j['variant']['augment']);self.assertNotIn('gain_db',j['variant'])
            self.assertIn(j['variant']['model'],('linear','sigmoid'))
            keys.append((j['variant']['name'],j['source'],j['w'],j['seed']))
        self.assertEqual(len(keys),len(set(keys)))
    def test_shared_histogram_control_matches_revised_sampling_target(self):
        from tools.starss23.codex.distribution_match import make_profile,label_bins
        root=Path('workspace/starss23_auto_codex/starss23_speed_matched')
        for w in (3,5):
            path=root/f'profile_old_{w}_dev_common.json'
            if not path.exists():self.skipTest('Shared profile not generated')
            profile=json.loads(path.read_text())
            with np.load(root/'features'/f'esc50_train_{w}_none_robust.npz') as d:new=d['y']
            with np.load(root/'features'/f'esc50_train_{w}_old_robust.npz') as d:old=d['y']
            with np.load(root/'features'/f'real_dev_{w}_robust.npz') as d:ref=d['y']
            expected=make_profile(new,ref,'dev')['target_histogram']
            actual=np.bincount(label_bins(old),weights=profile['item_probabilities'],minlength=6)
            np.testing.assert_allclose(actual,expected,atol=1e-12)
            self.assertTrue(np.isfinite(profile['expected_target_mean']))
            self.assertGreater(profile['effective_sample_size'],100)
    def test_actual_calibration_generalizes_to_independent_random_seed(self):
        p=Path('workspace/starss23_auto_codex/starss23_speed_matched/motion_calibration.json')
        if not p.exists():self.skipTest('Calibration data unavailable')
        c=json.loads(p.read_text())
        d=describe(random_scenes(np.random.default_rng(20261209),512,self.gait,c,c['parameters']))
        ref=c['reference_statistics']
        self.assertLess(abs(d['speed_mean']-ref['speed_mean']),.08)
        self.assertLess(abs(d['straightness_mean']-ref['straightness_mean']),.10)
        self.assertLess(abs(d['turn_mean']-ref['turn_mean']),.15)

if __name__=='__main__':unittest.main()
