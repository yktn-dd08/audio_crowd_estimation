"""tools/common のテスト。リポジトリのルートで: python -m unittest discover -s tools/common/tests -t ."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from tools.common import audio, denoise, files, noise, remote_zip, report_html, stats, trajectory


class FilesTest(unittest.TestCase):
    def test_json_sha_and_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sub/a.json'
            files.write_json(p, {'名前': [1, 2.5]}, trailing_newline=True)
            self.assertEqual(json.loads(p.read_text()), {'名前': [1, 2.5]})
            self.assertTrue(p.read_text().endswith('\n') and '名前' in p.read_text())
            with self.assertRaises(ValueError):
                files.write_json(p, {'x': float('nan')})
            self.assertEqual(files.sha256_file(p, chunk_size=3), hashlib.sha256(p.read_bytes()).hexdigest())

            @dataclass
            class Row:
                a: int
                b: str
            files.write_dataclass_csv(Path(d) / 'r.csv', [Row(1, 'x'), Row(2, 'y')])
            self.assertEqual((Path(d) / 'r.csv').read_text(), 'a,b\n1,x\n2,y\n')


class AudioTest(unittest.TestCase):
    def test_read_resample_and_channels(self):
        with tempfile.TemporaryDirectory() as d:
            x = np.random.default_rng(0).normal(0, .1, (48000, 4)).astype('float32')
            sf.write(Path(d) / 'a.wav', x, 48000, subtype='FLOAT')
            y = audio.read_audio(Path(d) / 'a.wav', fs=16000, channel=2)
            self.assertEqual(y.shape, (16000,))
            m = audio.read_multichannel(Path(d) / 'a.wav', start=.25, duration=.5, fs=16000, channels=4)
            self.assertEqual(m.shape, (4, 8000))
            with self.assertRaises(ValueError):
                audio.read_multichannel(Path(d) / 'a.wav', channels=2)

    def test_reference_rms(self):
        y = np.zeros(16000); y[8000:9600] = 1.0
        self.assertAlmostEqual(audio.reference_rms(y), 1.0)
        self.assertAlmostEqual(audio.reference_rms(np.pad(y, 5000)), 1.0)


class StatsTest(unittest.TestCase):
    def test_bootstrap_matches_rng_choice(self):
        v = np.random.default_rng(1).normal(size=9)
        a, b = np.random.default_rng(7), np.random.default_rng(7)
        np.testing.assert_array_equal(stats.bootstrap_means(v, 500, a), b.choice(v, (500, 9)).mean(1))

    def test_scores(self):
        self.assertEqual(stats.corr(np.ones(4), np.arange(4)), 0.)
        s = stats.score(np.array([0, 1.]), np.array([.5, 1.5]))
        self.assertEqual((s['mae'], s['bias'], s['out_of_range_fraction']), (.5, .5, .5))
        self.assertAlmostEqual(stats.macro_mae([0, 0, 0], [1, 1, 3], ['a', 'a', 'b']), 2.)

    def test_match_events_one_to_one(self):
        i, j = stats.match_events(np.array([0., 1., 2.]), np.array([.05, 1.3, 2.02]), .1)
        self.assertEqual(list(zip(i, j)), [(0, 0), (2, 2)])

    def test_label_profile(self):
        np.testing.assert_array_equal(stats.label_bins([0, .1, .2, .21, 1]), [0, 1, 1, 2, 5])
        prof = stats.make_profile(np.r_[np.zeros(10), np.linspace(.05, 1, 30)], np.array([0, .5, .9]), 'dev')
        self.assertAlmostEqual(sum(prof['item_probabilities']), 1.)
        self.assertAlmostEqual(prof['expected_zero_fraction'], .9 / 3 + .1 * 10 / 40)


class NoiseTest(unittest.TestCase):
    def test_gaussian_noise_power(self):
        y = np.random.default_rng(2).normal(0, .01, 16000 * 4)
        st, f, psd = noise.quiet_statistics(y)
        h = noise.gaussian_filter(f, psd, st['noise_power'])
        white, colored = noise.noise_pair(np.random.default_rng(3), 16000 * 20, st['noise_power'], h)
        self.assertAlmostEqual(np.mean(white.astype(float) ** 2) / st['noise_power'], 1, delta=.02)
        self.assertAlmostEqual(np.mean(colored.astype(float) ** 2) / st['noise_power'], 1, delta=.05)


class DenoiseTest(unittest.TestCase):
    def test_mbss_keeps_length_and_reduces_noise(self):
        rng = np.random.default_rng(4)
        noise_only = rng.normal(0, .05, (16000 * 4, 2))
        tone = np.r_[np.zeros(16000 * 3), np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000)]
        mb = denoise.MultiBandSpectralSubtraction()
        idx, info = mb.noise_frames(noise_only + tone[:, None] * 0, first_event_s=3.5, mode='first3s')
        npow = mb.estimate_noise(noise_only, idx)
        out, diag = mb.denoise(noise_only[:, 0] + tone, npow[0])
        self.assertEqual(len(out), len(tone))
        self.assertLess(np.mean(out[:16000 * 3] ** 2), np.mean(noise_only[:16000 * 3, 0] ** 2) / 4)
        self.assertEqual(len(diag['alpha_mean_min_max_by_band']), 4)
        q = denoise.quantile_spectral_subtraction(noise_only[:, 0].astype('float32'))
        self.assertEqual(q.shape, (16000 * 4,))


class TrajectoryTest(unittest.TestCase):
    def test_inside_and_occupancy(self):
        self.assertAlmostEqual(trajectory.inside_duration([-2, 0], [2, 0], 4.), 2.)
        t = np.array([0., 1., 2.]); xy = np.array([[-2., 0], [0, 0], [2, 0]])
        self.assertAlmostEqual(trajectory.occupancy(t, xy, 0, 2), .5)
        with self.assertRaises(ValueError):
            trajectory.occupancy(t, xy, 0, 2.2)

    def test_interpolate_and_crowd_csv(self):
        rows = trajectory.interpolate_one_second([0, .5, 2.7], [0, 1, 2], [0, 0, 1])
        self.assertEqual([r[0] for r in rows], [0, 1, 2])
        with tempfile.TemporaryDirectory() as d:
            trajectory.write_crowd_csv(Path(d) / 'c.csv', 'p', '2023-05-17 00:00:00', [(0, 0), (1, 2)])
            self.assertEqual((Path(d) / 'c.csv').read_text(),
                             'id,start_time,geom\np,2023-05-17 00:00:00,"LINESTRING (0.0000000000 0.0000000000, 1.0000000000 2.0000000000)"\n')

    def test_motion_stats_straight_line(self):
        t = np.arange(51) / 10; xy = np.c_[t * 1.2, np.zeros_like(t)]
        m = trajectory.motion_stats(t, xy)
        np.testing.assert_allclose(m['speed'], 1.2, atol=1e-9)
        self.assertAlmostEqual(m['straightness'], 1.)


class ReportHtmlTest(unittest.TestCase):
    def test_table_and_sections(self):
        self.assertEqual(report_html.html_table(['a'], [['<x>']], thead=False), '<table><tr><th>a</th></tr><tr><td>&lt;x&gt;</td></tr></table>')
        self.assertIn('<thead>', report_html.html_table(['a'], [[1]]))
        parts = report_html.sections_to_html([dict(title='T', blocks=[dict(type='p', text='a&b')])])
        self.assertEqual(parts, ['<h2 id="s0">T</h2>', '<p>a&amp;b</p>'])


class RemoteZipTest(unittest.TestCase):
    def test_reads_member_with_ranges(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            z.writestr('dir/a.wav', b'hello' * 100)
        data = buf.getvalue()

        def fake_urlopen(request, timeout):
            lo, hi = map(int, request.headers['Range'].split('=')[1].split('-'))
            r = mock.MagicMock(); r.status = 206; r.read.return_value = data[lo:hi + 1]
            r.__enter__.return_value = r
            return r
        with mock.patch('urllib.request.urlopen', fake_urlopen):
            reader = remote_zip.HttpRangeReader('http://example.invalid/x.zip', len(data))
            with zipfile.ZipFile(reader) as z:
                self.assertEqual(z.read('dir/a.wav'), b'hello' * 100)
            self.assertGreater(reader.transferred, 0)


if __name__ == '__main__':
    unittest.main()
