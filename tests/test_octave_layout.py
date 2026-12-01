import unittest
from unittest.mock import patch
import numpy as np
from oiia import engine as E
from oiia.progress import ProgressState, display_rate

class OctaveRateTest(unittest.TestCase):
    def test_octave_low_runs_and_silence(self):
        n=160; t=np.arange(n*E.HOP)/E.AR
        y=.16*np.sin(2*np.pi*260*t)+.07*np.sin(2*np.pi*520*t)+.05*np.sin(2*np.pi*780*t)
        p=np.full(n,float(E.midi(260))); p[25:50]-=24; p[80:110]-=12; p[130:140]=np.nan
        fixed,count=E.repair_subharmonics(y,p)
        self.assertEqual(count,55)
        np.testing.assert_allclose(fixed[np.isfinite(p)],E.midi(260))
        self.assertTrue(np.isnan(fixed[130:140]).all())

    def test_rap_render_repaired_contour_not_retriggered(self):
        n=120; t=np.arange(n*E.HOP)/E.AR
        f=E.hz(60); y=(.12*np.sin(2*np.pi*f*t)+.06*np.sin(4*np.pi*f*t)).astype(np.float32)
        p=np.full(n,60.); p[35:65]-=24
        with patch('oiia.neural.track',return_value=(y,p,np.full(n,.1),np.zeros(n))):
            ev=E.analyze(E.resample(y,E.AR,E.SR),E.load_bank(),mode='rap',word_timing='acoustic')
        self.assertEqual(len(ev),1); self.assertEqual(ev[0].note,60)
        np.testing.assert_allclose(ev[0].pitch,60.)
        rendered=E.render(ev,E.load_bank(),round(n*E.DT*E.SR))
        _,measured,*_=E.track(rendered)
        self.assertLess(abs(np.nanmedian(measured[40:60])-60),.5)

    def test_genuine_low_note_with_loud_harmonics(self):
        t=np.arange(E.AR)/E.AR; f=65.
        y=.08*np.sin(2*np.pi*f*t)+.22*np.sin(2*np.pi*2*f*t)+.05*np.sin(2*np.pi*3*f*t)
        p=np.full(100,float(E.midi(f)))
        fixed,count=E.repair_subharmonics(y,p)
        self.assertEqual(count,0); np.testing.assert_array_equal(fixed,p)

    def test_real_two_octave_change_and_glide(self):
        p=np.r_[np.full(50,float(E.midi(260))),np.full(50,float(E.midi(65))),np.linspace(E.midi(65),E.midi(260),100)]
        phase=2*np.pi*np.cumsum(np.repeat(E.hz(p),E.HOP))/E.AR
        y=.15*np.sin(phase)+.05*np.sin(2*phase)
        fixed,count=E.repair_subharmonics(y,p)
        self.assertEqual(count,0); np.testing.assert_array_equal(fixed,p)

    def test_iteration_rate_label(self):
        raw='42%|###| 42/100 [00:40<00:58, 1.02it/s]'
        self.assertIn('1.02 oiias per second',display_rate(raw))
        self.assertEqual(display_rate('4.2 MiB/s, 1.1s/it'),'4.2 MiB/s, 1.1s/it')
        p=ProgressState(); p.feed('Starting separation process')
        stage,percent=p.feed(raw)
        self.assertEqual(percent,42); self.assertIn('1.02 oiias per second',stage)
        self.assertNotIn('oiias per second',p.feed('Saving vocal stem to file')[0])
