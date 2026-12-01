import tempfile
from pathlib import Path
import unittest
import numpy as np
import soundfile as sf
import mido
from oiia import engine as E
from oiia.pipeline import Settings,build,bank_for

def analyze_acoustic(*args, **kwargs):
    return E.analyze(*args, word_timing='acoustic', **kwargs)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bank=E.load_bank()
    def test_target_pitch(self):
        for f in [65,100,160,220,440,880,1100]:
            e=E.Event(0,.5,round(float(E.midi(f))),'o',[float(E.midi(f))]*50,[.1]*50)
            y=E.render_event(e,self.bank['o']); _,p,*_=E.track(y,fmin=50,fmax=1400)
            self.assertGreater(np.isfinite(p).mean(),.75)
            self.assertLess(abs(np.nanmedian(p)-E.midi(f)),.35)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); n=E.SR*4; vocal=np.zeros(n,np.float32); t=np.arange(n)/E.SR
            backing=np.column_stack([.08*np.sin(2*np.pi*110*t),.08*np.sin(2*np.pi*165*t)])
            targets=[('o',57,.4),('i',60,1.3),('a',64,2.4)]
            for sample,note,start in targets:
                e=E.Event(0,.55,note,sample,[float(note)]*55,[.1]*55)
                y=E.render_event(e,self.bank[sample]); i=round(start*E.SR); vocal[i:i+len(y)]=y
            sf.write(d/'vocals.flac',vocal,E.SR); sf.write(d/'music.wav',backing,E.SR)
            p=build(d/'vocals.flac',d/'music.wav',Settings(offset=.1,device='cpu',backend='yin',word_timing='acoustic'),lambda _:None)
            print('Detected:',[(e.sample,e.note,round(e.start,2),round(e.end,2)) for e in p.events])
            for sample,note,start in targets:
                self.assertTrue(any(abs(e.start-start)<.10 and abs(e.note-note)<=1 and e.sample[0]==sample for e in p.events))
            p.export(d/'out.flac',d/'out.mid',d/'cat.wav',d/'notes.json',d/'backing.flac')
            mix,sr=sf.read(d/'out.flac'); cat,_=sf.read(d/'cat.wav'); self.assertEqual(sr,E.SR); self.assertEqual(mix.shape,(n,2)); self.assertEqual(len(cat),n)
            self.assertLess(np.max(np.abs(mix-(p.backing+p.cat[:,None])*p.headroom)),3e-6)
            self.assertTrue(np.allclose(cat[:int(.35*E.SR)],0,atol=1e-7))
            np.testing.assert_allclose(sf.read(d/'backing.flac')[0],p.backing,atol=2e-7)
            mf=mido.MidiFile(d/'out.mid'); notes=[m for m in mf.tracks[1] if m.type=='note_on']; self.assertEqual(len(notes),len(p.events)); self.assertTrue(any(m.type=='lyrics' for m in mf.tracks[1])); self.assertTrue(any(m.type=='pitchwheel' for m in mf.tracks[1]))
            time=0; on=[]
            for m in mf:
                time+=m.time
                if m.type=='note_on':on.append(time)
            self.assertLess(abs(on[0]-(p.events[0].start+.1)),.002)
    def test_alternate_bank(self):
        self.assertEqual(set(bank_for('automatic')),set(E.SAMPLES))
    def test_silence(self):
        with self.assertRaisesRegex(ValueError,'No voiced events'): analyze_acoustic(np.zeros(E.SR),self.bank)

if __name__=='__main__':unittest.main()
