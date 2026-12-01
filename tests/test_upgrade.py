import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
from oiia import engine as E
from oiia.pipeline import Settings, build, build_song
from oiia import separation

def analyze_acoustic(*args, **kwargs):
    return E.analyze(*args, word_timing='acoustic', **kwargs)



class UpgradeTest(unittest.TestCase):
    def test_same_pitch_rapid_articulations(self):
        bank = E.load_bank()
        vocal = np.zeros(E.SR, np.float32)
        starts = [.1 + i*.1 for i in range(8)]
        for start in starts:
            e = E.Event(0,.07,60,'o',[60.]*7,[.1]*7)
            y = E.render_event(e,bank['o'])
            a = round(start*E.SR)
            vocal[a:a+len(y)] = y
        events = analyze_acoustic(vocal,bank,mode='rap',backend='yin',style='acoustic')
        self.assertEqual(len(events),8)
        for event, start in zip(events,starts):
            self.assertLess(abs(event.start-start),.035)
            self.assertEqual(event.note,60)
            self.assertEqual(event.sample,'o')

    def test_song_routing_and_export_failure(self):
        # A separator integration boundary test, not a neural inference test.
        demo = E.ROOT/'demo'
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            source = d/'song.flac'
            source.write_bytes(b'fixture')
            with patch('oiia.separation.separate_song',return_value=(demo/'synthetic-vocals.flac',demo/'instrumental.flac')) as split:
                p=build_song(source,Settings(device='cpu',backend='yin',word_timing='acoustic'),lambda _:None)
            self.assertEqual(split.call_args.args[:2],(source,'cpu'))
            self.assertGreater(np.max(np.abs(p.cat)),.01)
            self.assertEqual(p.mix.shape[1],2)
            output=d/'mix.flac'; output.write_bytes(b'old file')
            with self.assertRaises(ValueError):
                p.export(output,cat_path=d/'invalid.mp3')
            self.assertEqual(output.read_bytes(),b'old file')
            self.assertEqual(list(d.glob('.oiia-*')),[])

    def test_cache_pair_and_failed_worker(self):
        # Simulated process output and exit status; actual audio decoding is independent.
        class Child:
            def __init__(self,command,**kwargs):
                self.stdout=iter(['Separation backend: cuda\n'])
                self.directory=Path(command[5]); self.status=0
                self.directory.joinpath('vocals.wav').write_bytes(b'v'*101)
                self.directory.joinpath('instrumental.wav').write_bytes(b'i'*101)
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def wait(self): return self.status
            def poll(self): return self.status
        class Failed(Child):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs); self.status=1
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); song=root/'song.wav'; song.write_bytes(b'song')
            with patch.object(separation,'cache_root',return_value=root/'cache'), patch.object(separation,'check_ai_dependencies'), patch.object(separation.runtime,'managed',return_value=False):
                with patch.object(separation.subprocess,'Popen',side_effect=Failed):
                    with self.assertRaisesRegex(RuntimeError,'Separation failed'):
                        separation.separate_song(song,'cuda',lambda _:None)
                self.assertEqual(list((root/'cache'/'stems').iterdir()),[])
                with patch.object(separation.subprocess,'Popen',side_effect=Child) as popen:
                    a=separation.separate_song(song,'cuda',lambda _:None)
                    b=separation.separate_song(song,'auto',lambda _:None)
                    self.assertEqual(a,b); self.assertEqual(popen.call_count,1)
                    self.assertTrue(all(p.is_file() for p in a))

if __name__=='__main__': unittest.main()
