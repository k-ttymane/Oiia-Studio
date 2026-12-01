"""Controlled regressions for word commitment and the quiet-vocal path."""
import unittest
from unittest.mock import patch
import numpy as np
from oiia import engine as E
from oiia import words
from oiia.pipeline import Settings


class WordGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bank=E.load_bank()

    def test_quiet_words_recovered_and_ee_ih_distinct(self):
        x=np.random.default_rng(3).normal(0,.00008,9*E.SR).astype(np.float32)
        fixtures=[('i',60,1,.5),('i2',60,1,1.6),('a',48,.025,5),('o',50,.025,6)]
        for sample,note,volume,start in fixtures:
            e=E.Event(0,.5,note,sample,[note]*50,[.1]*50)
            y=E.render_event(e,self.bank[sample]); a=round(start*E.SR)
            x[a:a+len(y)]+=volume*y
        opts=dict(mode='rap',style='acoustic',word_timing='acoustic')
        auto=E.analyze(x,self.bank,**opts)
        manual=E.analyze(x,self.bank,gate_mode='manual',**opts)
        self.assertEqual(len(auto),4)
        self.assertEqual([e.sample for e in auto[:2]],['i','i2'])
        self.assertEqual([e.note for e in auto],[60,60,48,50])
        self.assertEqual(len(manual),2)
        dry=E.render(auto,self.bank,len(x))
        self.assertFalse(np.any(dry[3*E.SR:4*E.SR]))
        self.assertGreater(np.sqrt(np.mean(dry[5*E.SR:int(5.5*E.SR)]**2)),.025)
        self.assertEqual(Settings().gate_mode,'auto')

    def test_sustained_glide_does_not_retrigger(self):
        n=100; p=np.linspace(45,67,n); r=np.full(n,.1); q=np.zeros(n)
        y=np.sin(2*np.pi*np.cumsum(np.repeat(E.hz(p),E.HOP))/E.AR).astype(np.float32)
        with patch('oiia.neural.track',return_value=(y,p,r,q)):
            events=E.analyze(np.zeros(E.SR),self.bank,mode='rap',word_timing='acoustic',style='cycle')
        self.assertEqual(len(events),1)
        np.testing.assert_array_equal(events[0].pitch,p)
        dry=E.render(events,self.bank,E.SR)
        self.assertGreater(np.sqrt(np.mean(dry[1000:4000]**2)),.02)
        self.assertGreater(np.sqrt(np.mean(dry[-4000:-1000]**2)),.02)

    def test_word_boundaries_override_pitch_and_internal_reattack(self):
        n=120; p=np.linspace(45,67,n); r=np.full(n,.1); q=np.zeros(n)
        p[18:25]=np.nan; r[18:25]=.001; q[18:25]=.9
        p[40:60]=np.nan; r[40:60]=.001; q[40:60]=.9
        y=np.sin(2*np.pi*130*np.arange(n*E.HOP)/E.AR).astype(np.float32)
        with patch('oiia.neural.track',return_value=(y,p,r,q)),patch('oiia.words.word_spans',return_value=[(0,.8),(.8,1.2)]) as align:
            ev=E.analyze(np.zeros(round(E.SR*1.2)),self.bank,mode='rap',word_timing='words',style='cycle')
        align.assert_called_once()
        self.assertEqual([(e.start,e.end,e.sample) for e in ev],[(0.,.8,'o'),(.8,1.2,'i')])
        self.assertEqual(ev[0].rms[42:58],[0.]*16)
        self.assertTrue(np.isfinite(ev[0].pitch).all())
        dry=E.render(ev,self.bank,round(E.SR*1.2))
        self.assertLess(np.max(np.abs(dry[round(.46*E.SR):round(.54*E.SR)])),.001)

    def test_word_intervals_and_missing_model(self):
        ids=words.ownership([(.4,.6),(-.5,.45),(.7,100)],100,.01)
        self.assertEqual(ids[44],0); self.assertEqual(ids[45],1)
        self.assertEqual(ids[65],-1); self.assertEqual(ids[-1],2)
        with patch('oiia.words.available',return_value=False), patch('oiia.words.runtime.managed',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'install-word-timing.bat'):
                words.word_spans(np.zeros(E.AR),'cuda',lambda _:None)
