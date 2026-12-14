import unittest
import numpy as np
import torch
from tools.starss23.codex.improve import balanced_scenes, SphereResponse, FrameCNN, crop_feature, macro_mae, FS

class ImprovementTests(unittest.TestCase):
    def test_balanced_targets_and_reproducibility(self):
        gait={'speed_mps_q25_q75':[.35,.9],'step_length_m_q25_q75':[.2,.47]}
        a=balanced_scenes(np.random.default_rng(71),100,gait)
        b=balanced_scenes(np.random.default_rng(71),100,gait)
        bins=np.bincount([min(4,int(s['target5']*5)) for s in a],minlength=5)
        self.assertTrue(np.all(bins==20))
        self.assertTrue(np.array_equal(a[40]['xy'],b[40]['xy']))
        self.assertTrue(all(0<=s['target3']<=1 and .2<=s['foot_step']<=.47 for s in a))

    def test_sphere_finite_preserves_reference_and_differs_between_channels(self):
        sphere=SphereResponse()
        self.assertTrue(np.isfinite(sphere.table).all())
        y=np.random.default_rng(2).normal(0,.01,FS//4).astype(np.float32)
        z=sphere.apply(y,np.array([.7,.2]),1.35)
        np.testing.assert_allclose(z[0],y,atol=1e-7)
        self.assertGreater(float(np.std(z[1]-z[0])),1e-5)

    def test_frame_supervision_and_mean(self):
        params=dict(freq_num=64,frame_num=301,layer_num=3,kernel_size=[9,23,23],dilation_size=[3,1,1],inter_ch=[16,13,12],pool_size=[2,1,1])
        model=FrameCNN(**params)
        x=torch.randn(2,64,301)
        logits=model.frames(x);p=model(x)
        self.assertEqual(logits.shape,(2,1,151))
        self.assertTrue(torch.allclose(p,logits.sigmoid().mean(-1)))
        p.mean().backward()
        self.assertGreater(model.frame_head.weight.grad.abs().sum().item(),0)

    def test_feature_shapes_and_amplitude_information(self):
        rng=np.random.default_rng(2)
        y=rng.normal(0,.001,(4,5*FS)).astype(np.float32)
        for method,bands in [('legacy',64),('lowfreq',64),('robust',128),('pcen',128),('multires',64),('spatial',166)]:
            x=crop_feature(y,3,method)
            self.assertEqual(x.shape,(bands,301));self.assertTrue(np.isfinite(x).all())
        x=crop_feature(y,5,'robust');z=crop_feature(y*2,5,'robust')
        self.assertGreater(float((z[:64]-x[:64]).mean()),1.3)

    def test_recording_macro_weighting(self):
        self.assertAlmostEqual(macro_mae(np.zeros(3),np.array([1.,0.,0.]),['a','b','b']),.5)

if __name__=='__main__':unittest.main()
