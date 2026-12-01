"""Regression: suppress correlated stem artifacts without chopping loud phrases."""
import unittest
from unittest.mock import patch
import numpy as np
from oiia import engine as E
from oiia.pipeline import Settings

class PhraseGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bank=E.load_bank()

    def test_real_audio_correlated_leak_and_three_phrases(self):
        t=np.arange(5*E.SR)/E.SR
        back=(.18*np.sin(2*np.pi*196*t)+.04*np.sin(2*np.pi*392*t)).astype('float32')
        vocal=.06*back+.0001*np.random.default_rng(9).normal(size=len(t)).astype('float32')
        phrases=[('a',64,1,.5,.5),('i2',58,.7,2.2,.6),('o',69,.2,3.6,.35)]
        for sample,note,vol,start,dur in phrases:
            e=E.Event(0,dur,note,sample,[note]*round(dur*100),[.1]*round(dur*100))
            y=E.render_event(e,self.bank[sample]); a=round(start*E.SR)
            vocal[a:a+len(y)]+=vol*y
        backing=np.column_stack([back,back])
        for mode in ('auto','strict'):
            with self.subTest(mode=mode):
                messages=[]
                events=E.analyze(vocal,self.bank,gate_mode=mode,word_timing='acoustic',backing=backing,progress=messages.append)
                self.assertEqual(len(events),3)
                self.assertTrue(any('backing-correlated frames rejected' in s for s in messages))
                for e,(_,note,_,start,dur) in zip(events,phrases):
                    self.assertAlmostEqual(e.start,start,delta=.03); self.assertAlmostEqual(e.end,start+dur,delta=.03)
                    # The weak highest note can be octave-ambiguous in YIN with
                    # this much bleed; verify pitch class separately from gate timing.
                    if note==69: self.assertEqual(e.note%12,note%12)
                    else: self.assertEqual(e.note,note)
                dry=E.render(events,self.bank,len(vocal))
                for a,b in [(0,.4),(1.2,2),(3,3.5),(4.1,5)]:
                    self.assertFalse(np.any(dry[round(a*E.SR):round(b*E.SR)]))
                self.assertGreater(np.sqrt(np.mean(dry[round(3.65*E.SR):round(3.9*E.SR)]**2)),.01)

    def test_strict_rejects_weak_short_pitch_hit_but_keeps_fast_loud_word(self):
        r=np.full(200,.0001); q=np.zeros(200); p=np.full(200,np.nan)
        for a,b,level in [(20,24,.007),(70,72,.1),(100,150,.1)]:
            r[a:b]=level; p[a:b]=60
        auto,_,_=E.phrase_gate(p,r,q,-22)
        strict,_,_=E.phrase_gate(p,r,q,-22,strict=True)
        self.assertTrue(auto[20:24].all()); self.assertFalse(strict[20:24].any())
        self.assertTrue(strict[70:72].all()); self.assertTrue(strict[100:150].all())
        Settings(gate_mode='strict').validate()

    def test_loud_phrase_bridges_confidence_dropout_not_silence(self):
        n=160; p=np.full(n,60.); r=np.full(n,.1); q=np.zeros(n)
        p[30:38]=np.nan; q[30:38]=.8; r[30:38]=.07
        p[90:98]=np.nan; q[90:98]=.8; r[90:98]=.0001
        y=np.sin(2*np.pi*262*np.arange(n*E.HOP)/E.AR).astype(np.float32)
        with patch('oiia.neural.track',return_value=(y,p,r,q)):
            ev=E.analyze(np.zeros(round(n*E.DT*E.SR)),self.bank,gate_mode='strict',word_timing='acoustic')
        self.assertTrue(any(e.start<.30 and e.end>.38 for e in ev))
        self.assertTrue(all(e.end<=.90 or e.start>=.98 for e in ev))
        dry=E.render(ev,self.bank,round(n*E.DT*E.SR))
        self.assertGreater(np.sqrt(np.mean(dry[round(.31*E.SR):round(.37*E.SR)]**2)),.02)
        self.assertFalse(np.any(dry[round(.92*E.SR):round(.96*E.SR)]))

    def test_bleed_rejection_handles_antiphase_stereo_and_short_backing(self):
        t=np.arange(E.AR)/E.AR; b=.4*np.sin(2*np.pi*220*t); v=.05*b
        backing=E.resample(np.column_stack([b,-b]),E.AR,E.SR)
        rejected=E.backing_bleed(v,backing[:E.SR//2],100,strict=True)
        self.assertTrue(rejected[5:45].all()); self.assertFalse(rejected[55:].any())
