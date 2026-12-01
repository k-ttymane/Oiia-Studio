"""Regression tests use the real CPU analysis and bundled source bank."""
import unittest
from unittest.mock import patch
import numpy as np
from oiia import engine as E
from oiia.pipeline import Settings

def analyze_acoustic(*args, **kwargs):
    return E.analyze(*args, word_timing='acoustic', **kwargs)



class NoiseAndStyleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = E.load_bank()
        t = np.arange(4*E.SR)/E.SR
        rng = np.random.default_rng(15)
        # A periodic backing leak is more difficult than white noise alone.
        cls.vocal = (.004*np.sin(2*np.pi*196*t) + .003*rng.normal(size=len(t))).astype(np.float32)
        cls.starts = [1., 1.3, 1.6, 1.9, 2.2, 2.5]
        for start in cls.starts:
            e = E.Event(0,.17,60,'a',[60.]*17,[.1]*17)
            y = E.render_event(e,cls.bank['a'])
            a = round(start*E.SR)
            cls.vocal[a:a+len(y)] += y

    def test_actual_noisy_audio_and_repeated_vowel_styles(self):
        acoustic = analyze_acoustic(self.vocal,self.bank,mode='rap',style='acoustic')
        varied = analyze_acoustic(self.vocal,self.bank,mode='rap')
        cycle = analyze_acoustic(self.vocal,self.bank,mode='rap',style='cycle')
        self.assertEqual(Settings().style,'varied')
        self.assertEqual([e.sample for e in acoustic],['a']*6)
        self.assertEqual([e.sample for e in cycle],['o','i','i2','a','o','i'])
        families = [e.sample[0] for e in varied]
        self.assertEqual(set(families),{'o','i','a'})
        self.assertFalse(any(a==b==c for a,b,c in zip(families,families[1:],families[2:])))
        for events in (acoustic,varied,cycle):
            self.assertEqual(len(events),len(self.starts))
            for e,start in zip(events,self.starts):
                self.assertLess(abs(e.start-start),.03)
                self.assertEqual(e.note,60)
            dry = E.render(events,self.bank,len(self.vocal))
            self.assertGreater(np.max(np.abs(dry)),.05)
            self.assertFalse(np.any(dry[:round(.95*E.SR)]))
            self.assertFalse(np.any(dry[round(2.75*E.SR):]))
            for start in self.starts[:-1]:
                self.assertFalse(np.any(dry[round((start+.21)*E.SR):round((start+.27)*E.SR)]))
        self.assertEqual([(e.start,e.end,e.pitch) for e in varied],[(e.start,e.end,e.pitch) for e in cycle])

    def test_confidence_and_gate_are_reapplied_after_pitch_tracker(self):
        # Even if a neural tracker supplies pitch during a low-energy or
        # uncertain interval, the shared analysis must not render it.
        r = np.r_[np.full(50,.003),np.full(30,.1),np.full(50,.1),np.full(50,.003)]
        p = np.full(len(r),60.)
        q = np.r_[np.zeros(80),np.full(50,.9),np.zeros(50)]
        y = np.sin(2*np.pi*262*np.arange(len(r)*E.HOP)/E.AR).astype(np.float32)
        with patch('oiia.neural.track',return_value=(y,p,r,q)):
            events = analyze_acoustic(np.zeros(round(len(r)*E.DT*E.SR),np.float32),self.bank,backend='crepe',mode='rap')
        self.assertTrue(events)
        self.assertTrue(all(e.start>=.5 and e.end<=.8 for e in events))

    def test_gate_does_not_erase_continuous_loud_vocal(self):
        self.assertLess(E.vocal_gate(np.full(100,.1),-22),.1)
        self.assertGreater(E.vocal_gate(np.r_[np.full(500,.003),np.full(50,.1)],-22),.003)
