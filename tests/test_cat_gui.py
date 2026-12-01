"""Native Tk smoke: run with a desktop or xvfb-run on Linux."""
import threading
import tempfile
import numpy as np
import soundfile as sf
from oiia import engine as E
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from oiia.gui import Studio


class CatGuiTest(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'No Tk display: {exc}')
        self.studio = Studio(self.root)
        self.studio.fields['word_timing'].set('acoustic')
        self.assertEqual(len(self.studio.cat.frames),44)
        self.assertEqual(str(self.studio.cat.cget("image")),str(self.studio.cat.idle))
        self.root.update()

    def tearDown(self):
        if hasattr(self, 'studio'):
            self.studio.close()

    def wait_for(self, condition, timeout=15):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            self.root.update()
            time.sleep(.01)
        self.assertTrue(condition(), 'Timed out waiting for GUI state')

    def test_first_launch_runtime_preferences(self):
        s=self.studio
        with patch('oiia.gui.runtime.managed',return_value=True), patch('oiia.gui.runtime.preference',return_value='stems'), patch.object(s,'runtime_dialog') as dialog:
            s.initial_runtime()
            dialog.assert_not_called()
            self.assertEqual(s.source_mode.get(),'stems')
            self.assertEqual(s.fields['backend'].get(),'yin')
            self.assertEqual(s.fields['word_timing'].get(),'acoustic')
        with patch('oiia.gui.runtime.managed',return_value=True), patch('oiia.gui.runtime.preference',return_value='cuda'), patch('oiia.gui.runtime.installed',return_value=None), patch.object(s,'runtime_dialog') as dialog:
            s.initial_runtime(); dialog.assert_called_once_with(initial=True)

    def test_managed_gpu_setup_no_python_picker(self):
        from tkinter import ttk
        s=self.studio
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        with patch('oiia.gui.runtime.hardware',return_value='Test NVIDIA'), \
             patch('oiia.gui.runtime.installed',return_value=None), \
             patch('oiia.gui.runtime.preference',return_value='system'), \
             patch('oiia.gui.runtime.install') as install, \
             patch('oiia.gui.runtime.reverify_saved') as verify, \
             patch('oiia.gui.messagebox.askyesno',return_value=True) as confirm, \
             patch('oiia.system_cuda.toolkit_candidates',return_value=[Path('CUDA/v13.5')]), \
             patch('oiia.system_cuda.toolkit_status',return_value='CUDA Toolkit 13.5 detected'):
            s.runtime_dialog(initial=True)
            dialog=next(w for w in self.root.winfo_children() if isinstance(w,tk.Toplevel))
            widgets=list(descendants(dialog))
            self.assertFalse(any(isinstance(w,ttk.Entry) for w in widgets))
            self.assertFalse(any(isinstance(w,ttk.Radiobutton) and w.cget('value')=='system' for w in widgets))
            next(w for w in widgets if isinstance(w,ttk.Radiobutton) and w.cget('value')=='cuda').invoke()
            next(w for w in widgets if isinstance(w,ttk.Button) and w.cget('text')=='Continue').invoke()
            self.wait_for(lambda:not s.busy)
            install.assert_called_once(); verify.assert_not_called()
            self.assertEqual(install.call_args.args[0],'cuda')
            self.assertIn('bundled Python',confirm.call_args.args[1])
            self.assertIn('NVIDIA CUDA',s.status.get())

    def test_recover_gui_never_downloads(self):
        from tkinter import ttk
        s=self.studio
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        with patch('oiia.gui.runtime.hardware',return_value='Test NVIDIA'), \
             patch('oiia.gui.runtime.installed',return_value=None), \
             patch('oiia.gui.runtime.preference',return_value=None), \
             patch('oiia.gui.runtime.recovery_candidates',side_effect=lambda mode: [(Path('python.exe'),True,True)] if mode=='cuda' else []), \
             patch('oiia.gui.runtime.recover') as recover, \
             patch('oiia.gui.runtime.install') as install, \
             patch('oiia.gui.messagebox.askyesno',return_value=True) as confirm, \
             patch('oiia.system_cuda.toolkit_candidates',return_value=[Path('CUDA/v13.5')]), \
             patch('oiia.system_cuda.toolkit_status',return_value='CUDA Toolkit 13.5 detected'):
            s.runtime_dialog(initial=True)
            dialog=next(w for w in self.root.winfo_children() if isinstance(w,tk.Toplevel))
            widgets=list(descendants(dialog))
            gpu=next(w for w in widgets if isinstance(w,ttk.Radiobutton) and w.cget('value')=='cuda')
            self.assertIn('Existing AI files found',gpu.cget('text'))
            gpu.invoke()
            next(w for w in widgets if isinstance(w,ttk.Button) and w.cget('text')=='Continue').invoke()
            self.wait_for(lambda:not s.busy)
            recover.assert_called_once(); install.assert_not_called()
            self.assertIn('No package downloads',confirm.call_args.args[1])

    def test_song_without_runtime_opens_setup_before_work(self):
        s=self.studio
        s.source_mode.set('song'); s.song.set('test.flac')
        with patch('oiia.gui.runtime.managed',return_value=True), \
             patch('oiia.gui.runtime.resolve',return_value=(None,'stems')), \
             patch('oiia.gui.messagebox.showinfo'), patch.object(s,'runtime_dialog') as dialog, patch.object(s,'work') as work:
            s.analyze(); dialog.assert_called_once(); work.assert_not_called()

    def test_render_and_error_stop_animation(self):
        s = self.studio
        self.assertEqual(s.cat.index, 0)
        self.assertIsNone(s.cat.timer)
        self.assertEqual(s.cat.place_info().get('anchor'), 'ne')
        self.assertEqual(s.cat.place_info().get('relx'), '1')
        self.assertGreaterEqual(len(s.cat.frames), 8)
        s.source_mode.set('stems')
        demo = Path(__file__).resolve().parents[1] / 'demo'
        s.vocal.set(str(demo / 'synthetic-vocals.flac'))
        s.music.set(str(demo / 'instrumental.flac'))
        s.fields['backend'].set('yin')
        s.fields['device'].set('cpu')
        s.analyze()
        self.assertTrue(s.busy)
        first = s.cat.index
        self.wait_for(lambda: s.cat.index != first)
        advanced = s.cat.index
        self.wait_for(lambda: s.cat.index != advanced)
        self.wait_for(lambda: not s.busy)
        self.assertIsNotNone(s.project)
        self.assertGreater(len(s.project.events), 0)
        self.assertIsNone(s.cat.timer)
        self.assertEqual(s.cat.index, 0)
        # Hold an intentionally failing worker until the animation has advanced.
        release = threading.Event()
        def fail(_progress):
            release.wait(5)
            raise RuntimeError('Synthetic failure')
        with patch('oiia.gui.messagebox.showerror') as dialog:
            s.work(fail)
            try:
                first = s.cat.index
                self.wait_for(lambda: s.cat.index != first)
                advanced = s.cat.index
                self.wait_for(lambda: s.cat.index != advanced)
            finally:
                release.set()
            self.wait_for(lambda: not s.busy)
            dialog.assert_called_once()
            self.assertIsNone(s.cat.timer)
            self.assertEqual(s.cat.index, 0)

    def test_bundled_animation_wraps_while_worker_is_running(self):
        s = self.studio
        release = threading.Event()
        def hold(_progress):
            release.wait(8)
            raise RuntimeError('Synthetic completion')
        with patch('oiia.gui.messagebox.showerror'):
            s.work(hold)
            try:
                self.wait_for(lambda: s.cat.index >= 40)
                self.assertTrue(s.busy)
                self.wait_for(lambda: s.cat.index < 4)
                self.assertTrue(s.busy)
                self.wait_for(lambda: s.cat.index >= 5)
                self.assertTrue(s.busy)
            finally:
                release.set()
            self.wait_for(lambda: not s.busy)
        self.assertIsNone(s.cat.timer)
        self.assertEqual(str(s.cat.cget('image')),str(s.cat.idle))

    def test_footer_reserved_at_minimum_and_scaled_font(self):
        s=self.studio
        self.root.tk.call('tk','scaling',1.75)
        for w,h in [(1080,1020),(950,820)]:
            self.root.geometry(f'{w}x{h}')
            s.tabs.select(s.logs_tab)
            s.status.set('A long processing status ' * 9)
            self.root.update()
            c=s.progress_canvas
            self.assertTrue(c.winfo_ismapped())
            self.assertGreaterEqual(c.winfo_height(),24)
            self.assertLessEqual(c.winfo_rooty()+c.winfo_height(),self.root.winfo_rooty()+self.root.winfo_height())
            self.assertTrue(s.tabs.winfo_ismapped())
            self.assertGreaterEqual(s.tabs.winfo_height(),100)
            self.assertGreater(c.winfo_rooty(),s.tabs.winfo_rooty())

    def test_live_log_and_save(self):
        s=self.studio; release=threading.Event()
        def work(progress):
            progress('Starting separation process for audio_file_path: demo.wav')
            progress('42%|####| 42/100 [00:40<00:58, 1.02it/s]')
            release.wait(4)
            return 'Export complete'
        s.work(work,kind='exported')
        try:
            self.wait_for(lambda: s.progress_percent==42)
            self.assertTrue(s.busy)
            self.assertIn('42%|',s.log_text.get('1.0','end'))
            self.assertIn('1.02 oiias per second',s.log_text.get('1.0','end'))
            self.assertIn('1.02 oiias per second',s.stage_text.get())
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'saved.log'
                with patch('oiia.gui.filedialog.asksaveasfilename',return_value=str(path)):
                    s.save_log()
                self.assertIn('42%|',path.read_text())
                self.assertIn('1.02it/s',path.read_text())
        finally: release.set()
        self.wait_for(lambda: not s.busy)
        self.assertEqual(s.progress_percent,100)

    def test_selected_source_and_export_never_reuse_old_mix(self):
        s=self.studio
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            t=np.arange(E.SR)/E.SR
            vocal=d/'different-vocal.wav'; E.save_audio(vocal,np.sin(2*np.pi*220*t).astype(np.float32)*.1)
            left=d/'first-backing.wav'; right=d/'second-backing.wav'
            E.save_audio(left,np.column_stack([.09*np.sin(2*np.pi*160*t),np.zeros_like(t)]))
            E.save_audio(right,np.column_stack([np.zeros_like(t),.15*np.sin(2*np.pi*310*t)]))
            song=d/'new song [test].flac'; song.write_bytes(b'fake separator input')
            s.fields['backend'].set('yin'); s.fields['device'].set('cpu')
            s.song.set(str(song)); s.vocal.set(str(vocal)); s.music.set(str(left))
            # The full-song mode must ignore the independently populated stem fields.
            with patch('oiia.separation.separate_song',return_value=(vocal,right)) as split:
                s.analyze(); self.wait_for(lambda: not s.busy)
                self.assertEqual(split.call_args.args[0],str(song))
            self.assertEqual(s.loaded_paths,(str(song),))
            self.assertIn(song.name,s.rendered_source.get())
            self.assertTrue(s.source_widgets[1][1].instate(['disabled']))
            first=s.project.mix.copy()
            self.assertGreater(np.std(first[:,1]-first[:,0]),.05)
            s.source_mode.set('stems')
            self.assertTrue(s.buttons[2].instate(['disabled']))
            s.analyze(); self.wait_for(lambda: not s.busy)
            self.assertEqual(s.loaded_paths,(str(vocal),str(left)))
            self.assertFalse(np.allclose(first,s.project.mix))
            out=d/'selected.flac'
            with patch('oiia.gui.filedialog.asksaveasfilename',return_value=str(out)):
                s.export(); self.wait_for(lambda: not s.busy)
            audio,sr=sf.read(out,dtype='float32')
            self.assertEqual(sr,E.SR)
            np.testing.assert_allclose(audio,s.project.mix,atol=2e-7)
            self.assertTrue(out.with_suffix('.mid').is_file())
            s.music.set(str(d/'missing.wav'))
            with patch('oiia.gui.messagebox.showerror') as error:
                s.analyze(); self.wait_for(lambda: not s.busy)
                error.assert_called_once()
            self.assertIsNone(s.project)
            self.assertTrue(s.buttons[2].instate(['disabled']))


if __name__ == '__main__':
    unittest.main()
