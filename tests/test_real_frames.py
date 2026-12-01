import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from oiia.cat import decode_loop, source_count, ASSETS
from oiia.separation import check_ai_dependencies


class RealFramesTest(unittest.TestCase):
    def test_original_frames_and_idle_holds(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            frames=[Image.new('RGB',(128,128),(0,255,0)) for _ in range(3)]
            for i,frame in enumerate(frames): frame.paste((20,50,70),(10+i*30,25,30+i*30,75))
            source=d/'original.gif'
            frames[0].save(source,save_all=True,append_images=frames[1:]+[frames[0]],duration=[1000,40,40,800],loop=0)
            result,delays=decode_loop(source)
            self.assertEqual(len(result),3)
            self.assertEqual([f.tobytes() for f in result],[f.tobytes() for f in frames])
            self.assertEqual(delays,[60,40,40])
            still=d/'fake.gif'; frames[0].save(still,format='PNG')
            with self.assertRaisesRegex(ValueError,'PNG with only one frame'): source_count(still)
    def test_bundled_spin_has_no_standing_holds(self):
        import numpy as np
        frames,delays=decode_loop(ASSETS/'bundled-cat-loop.png')
        self.assertEqual(len(frames),44)
        self.assertEqual(delays,[30]*44)
        values=[np.asarray(f,dtype=float) for f in frames]
        self.assertTrue(all(f.getpixel((0,0))[1]>230 for f in frames))
        # Source spin frames are moving, including the wrap boundary.
        self.assertGreater(min(np.abs(a-b).mean() for a,b in zip(values,values[1:]+values[:1])),4.)

    def test_missing_torch_actionable(self):
        with patch('oiia.separation.importlib.util.find_spec',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'setup-windows.bat /cuda'): check_ai_dependencies()
