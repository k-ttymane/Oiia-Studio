import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
from oiia import engine as E
from oiia.progress import ProgressState
from oiia.paths import UPGRADE_CODE
from oiia.updater import validate_update

def analyze_acoustic(*args, **kwargs):
    return E.analyze(*args, word_timing='acoustic', **kwargs)



class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bank=E.load_bank()

    def test_batched_lpc_matches_scalar(self):
        y=np.random.default_rng(5).normal(size=E.AR)
        p=np.pad(y,(240,240)); expected=np.array([E.envelope(p[i*E.HOP:i*E.HOP+480]) for i in range(100)])
        np.testing.assert_allclose(E.features(y,100,2),expected,atol=1e-8)

    def test_low_pitch_no_dead_grains(self):
        e=E.Event(0,.7,36,'a',[36.]*70,[.1]*70)
        y=E.render_event(e,self.bank['a'])
        windows=np.lib.stride_tricks.sliding_window_view(y[500:-500],220)[::110]
        rms=np.sqrt(np.mean(windows**2,axis=1))
        self.assertGreater(np.percentile(rms,5),.02)
        _,p,*_=E.track(y,fmin=50)
        self.assertLess(abs(np.nanmedian(p)-36),.5)

    def test_parallel_mix_matches_serial_and_constant_backing(self):
        events=[E.Event(i*.1,(i+1)*.1,48,E.SAMPLES[i%4],[48.]*10,[.1]*10) for i in range(12)]
        n=E.SR*2; a=E.render(events,self.bank,n,workers=1); b=E.render(events,self.bank,n,workers=3)
        np.testing.assert_array_equal(a,b)
        t=np.arange(n)/E.SR; backing=np.column_stack([.7*np.sin(2*np.pi*6000*t),.7*np.sin(2*np.pi*8000*t)]).astype(np.float32)
        mix,g=E.blend(backing,a,0,6)
        np.testing.assert_allclose(mix-a[:,None]*10**(.3)*g,backing*g,atol=3e-7)
        # No re-articulation gap reaching digital silence at an adjacent boundary.
        j=round(.1*E.SR); self.assertGreater(np.sqrt(np.mean(a[j-100:j+100]**2)),.01)
        self.assertFalse(np.any(a[round(1.3*E.SR):]))

    def test_gap_recovery_but_not_noise(self):
        p=np.full(100,48.); r=np.full(100,.1); q=np.zeros(100)
        p[30:34]=np.nan; q[30:34]=.65; r[30:34]=.08
        p[60:70]=np.nan; r[60:70]=.001
        y=np.sin(2*np.pi*130.8*np.arange(E.AR)/E.AR).astype(np.float32)
        with patch('oiia.neural.track',return_value=(y,p,r,q)):
            ev=analyze_acoustic(np.zeros(E.SR),self.bank,style='acoustic')
        self.assertTrue(any(e.start<.30 and e.end>.34 for e in ev))
        self.assertTrue(all(e.end<=.60 or e.start>=.70 for e in ev))

    def test_progress_actual_stages(self):
        p=ProgressState()
        p.feed('Loading model model.ckpt...'); self.assertEqual(p.feed('30%|###| 300M/1G')[1],30)
        p.feed('Starting separation process for audio_file_path: song.flac'); self.assertEqual(p.feed('95%|###| 95/100')[1],95)
        self.assertIsNone(p.feed('Saving Instrumental stem to instrumental.wav...')[1])
        self.assertIsNone(p.feed('Pitch backend: CREPE full on cuda')[1])
        self.assertEqual(p.feed('Synthesizing cat syllables 25/100…')[1],25)
        self.assertEqual(p.feed('Worker completed successfully.')[1],100)

    def test_update_family_and_downgrade(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'new.msi'; path.touch()
            props={'ProductName':'OIIA Studio','UpgradeCode':UPGRADE_CODE,'ProductVersion':'2.9.0'}
            with patch('oiia.updater.read_msi_properties',return_value=props):
                self.assertEqual(validate_update(path),'2.9.0')
                props['ProductVersion']='2.5.0'
                with self.assertRaises(ValueError): validate_update(path)
                props['ProductVersion']='3.0.0'; props['UpgradeCode']='other'
                with self.assertRaises(ValueError): validate_update(path)
