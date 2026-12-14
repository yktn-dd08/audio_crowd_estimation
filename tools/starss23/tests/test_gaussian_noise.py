import unittest
import numpy as np
from scipy import signal
from tools.starss23.codex.gaussian_noise import quiet_statistics,gaussian_filter,noise_pair,FS

class GaussianNoiseTests(unittest.TestCase):
    def test_quiet_power_rejects_loud_events_and_dc(self):
        rng=np.random.default_rng(9)
        y=rng.normal(0,.001,FS*5)
        for start in range(0,len(y),FS//2):y[start:start+FS//50]+=.05*np.sin(np.arange(FS//50)*.3)
        stats,f,p=quiet_statistics(y+.3)
        self.assertAlmostEqual(stats['noise_power'],1e-6,delta=1.5e-7)
        self.assertGreater(stats['total_power'],10*stats['noise_power'])
        self.assertAlmostEqual(np.trapezoid(p,f),stats['noise_power'],delta=1e-12)

    def test_gaussian_power_and_color(self):
        f=np.linspace(0,FS/2,513)
        psd=np.exp(-(f/500)**2)+.001
        power=8e-7
        h=gaussian_filter(f,psd,power)
        self.assertAlmostEqual(np.sum(h*h),power,delta=1e-15)
        white,colored=noise_pair(np.random.default_rng(2),FS*30,power,h)
        self.assertAlmostEqual(float(np.mean(white.astype(float)**2)),power,delta=.02*power)
        self.assertAlmostEqual(float(np.mean(colored.astype(float)**2)),power,delta=.08*power)
        self.assertLess(abs(float(np.mean(white))),.01*np.sqrt(power))
        freq,wp=signal.welch(white,FS,nperseg=1024)
        _,cp=signal.welch(colored,FS,nperseg=1024)
        low=(freq>50)&(freq<800);high=(freq>3000)&(freq<6000)
        self.assertGreater(float(cp[low].mean()/cp[high].mean()),20)
        self.assertLess(float(wp[low].mean()/wp[high].mean()),1.2)

    def test_reproducibility_without_forcing_sample_power(self):
        f=np.linspace(0,FS/2,513);h=gaussian_filter(f,np.ones(513),1e-6)
        a,_=noise_pair(np.random.default_rng(7),80000,1e-6,h)
        b,_=noise_pair(np.random.default_rng(7),80000,1e-6,h)
        c,_=noise_pair(np.random.default_rng(8),80000,1e-6,h)
        np.testing.assert_array_equal(a,b)
        self.assertNotEqual(float(np.mean(a*a)),float(np.mean(c*c)))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):quiet_statistics(np.zeros(100))
        with self.assertRaises(ValueError):gaussian_filter(np.linspace(0,FS/2,513),np.ones(513),0)

if __name__=='__main__':unittest.main()
