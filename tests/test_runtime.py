"""Offline lifecycle and subprocess boundary checks. No CUDA claims."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from oiia import runtime, neural, words, engine
from oiia.progress import ProgressState


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        p=patch.object(runtime,'data_root',return_value=self.base); p.start(); self.addCleanup(p.stop)

    def fake_create(self,directory,progress,cancel):
        exe=directory/'python.exe'; exe.touch(); return exe,True

    def candidate(self,mode='cuda',verify=None,cancel=None):
        with patch.object(runtime,'create_interpreter',side_effect=self.fake_create), \
             patch.object(runtime.shutil,'disk_usage',return_value=SimpleNamespace(free=100*1024**3)), \
             patch.object(runtime,'stream') as stream, patch.object(runtime,'invoke',side_effect=verify):
            result=runtime.install_candidate(mode,lambda _:None,cancel or threading.Event())
        calls=[list(map(str,c.args[0])) for c in stream.call_args_list]
        return result,calls

    def test_opt_out_no_ai_and_cached_runtime(self):
        self.assertIsNone(runtime.preference())
        self.assertIsNone(runtime.resolve(required=False)[0])
        runtime.select('stems')
        with self.assertRaisesRegex(RuntimeError,'AI runtime not installed'):
            runtime.resolve('cuda')
        exe,calls=self.candidate()
        self.assertEqual(runtime.resolve(),(exe,'cuda'))
        self.assertEqual(runtime.describe('cuda'),'Cached / verified')
        self.assertTrue(any('torch==2.11.0+cu128' in c for c in calls))
        self.assertTrue(any('onnxruntime-gpu==1.22.0' in c for c in calls))
        self.assertTrue(any('openai-whisper==20250625' in c for c in calls))
        runtime.select('stems'); self.assertIsNone(runtime.resolve('cuda',required=False)[0]); self.assertEqual(runtime.installed('cuda'),exe)
        runtime.select('cuda')
        with patch.object(runtime,'ABI','different'):
            self.assertIsNone(runtime.installed('cuda'))
            self.assertEqual(runtime.describe('cuda'),'Update or repair required')

    def test_failed_or_cancelled_candidate_preserves_previous(self):
        old,_=self.candidate()
        with self.assertRaisesRegex(RuntimeError,'verification failed'):
            self.candidate(verify=RuntimeError('verification failed'))
        self.assertEqual(runtime.installed('cuda'),old)
        cancel=threading.Event()
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            self.candidate(verify=lambda *_:cancel.set(),cancel=cancel)
        self.assertEqual(runtime.installed('cuda'),old)
        self.assertEqual(len(list((runtime.root()/'versions').iterdir())),1)
        new,_=self.candidate('cpu'); self.assertEqual(runtime.resolve(),(new,'cpu'))
        self.assertTrue(old.is_file())

    def test_child_stream_and_cancel(self):
        lines=[]
        runtime.stream([sys.executable,'-u','-c','print("hello")'],lines.append)
        self.assertEqual(lines,['hello'])
        cancel=threading.Event()
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            runtime.stream([sys.executable,'-u','-c','import time; print("ready"); time.sleep(30)'],lambda _:cancel.set(),cancel)

    def test_child_failure_diagnostics(self):
        lines = []
        with self.assertRaisesRegex(RuntimeError, r'exit 7.*specific failure'):
            runtime.stream([sys.executable, '-u', '-c', 'print("specific failure"); raise SystemExit(7)'], lines.append)
        self.assertEqual(lines, ['specific failure'])
        with self.assertRaisesRegex(RuntimeError, r'exit 8.*no diagnostic output'):
            runtime.stream([sys.executable, '-u', '-c', 'raise SystemExit(8)'], lines.append)

    def test_managed_pitch_and_words_use_worker(self):
        exe,_=self.candidate()
        def worker(path,args,progress):
            self.assertEqual(path,exe); self.assertEqual(args[-1],'cuda')
            self.assertEqual(np.load(args[1],allow_pickle=False).shape,(100,))
            if args[0]=='pitch': np.savez(args[2],y=np.zeros(100),pitch=np.array([60.]),rms=np.array([.2]),quality=np.array([.1]))
            else: Path(args[2]).write_text('[[0, 0.2]]')
        with patch.object(runtime,'managed',return_value=True),patch.object(runtime,'invoke',side_effect=worker) as invoke:
            self.assertEqual(neural.track(np.zeros(100),-22,'crepe','auto',print)[1].tolist(),[60.])
            self.assertEqual(words.word_spans(np.zeros(100),'auto',print),[[0,.2]])
            self.assertEqual(invoke.call_count,2)
        runtime.select('stems')
        with patch.object(runtime,'managed',return_value=True),patch.object(engine,'track',return_value='fallback'):
            self.assertEqual(neural.track(np.zeros(100),-22,'auto','auto',print),'fallback')

    def test_original_pip_cache_reused_without_copy(self):
        local=self.base/'local'; original=local/'pip'/'Cache'; original.mkdir(parents=True)
        with patch.dict(os.environ,{'LOCALAPPDATA':str(local)}):
            self.assertEqual(runtime.download_cache(),original)
            (self.base/'downloads'/'http-v2').mkdir(parents=True)
            self.assertEqual(runtime.download_cache(),self.base/'downloads')

    def test_portable_interpreter_clone_and_probe(self):
        source=self.base/'core'; source.mkdir(); (source/'Lib').mkdir()
        for name in ('python.exe','python311.dll','python311._pth','Lib/os.py'):
            (source/name).touch()
        target=self.base/'clone'
        with patch.dict(os.environ,{'OIIA_PORTABLE':'1'}), patch.object(runtime.sys,'executable',str(source/'python.exe')), patch.object(runtime,'probe_interpreter') as probe:
            exe,portable=runtime.create_interpreter(target,print,threading.Event())
            self.assertTrue(portable); self.assertEqual(exe,target/'python.exe')
            self.assertFalse((target/'python311._pth').exists())
            probe.assert_called_once()
            (source/'pyvenv.cfg').touch()
            with self.assertRaisesRegex(RuntimeError,'Bundled Python is incomplete'):
                runtime.create_interpreter(self.base/'broken',print,threading.Event())

    def test_recover_lost_registration_without_downloads(self):
        exe,_=self.candidate()
        (runtime.root()/'cuda.json').unlink()
        self.assertIsNone(runtime.installed('cuda'))
        self.assertIn('Existing AI files found',runtime.describe('cuda'))
        with patch.object(runtime,'probe_interpreter'), patch.object(runtime,'invoke') as invoke, patch.object(runtime,'stream') as stream:
            self.assertEqual(runtime.recover('cuda'),exe)
            invoke.assert_called_once_with(exe,('verify','cuda'),unittest.mock.ANY,unittest.mock.ANY)
            stream.assert_not_called()
        self.assertEqual(runtime.resolve(),(exe,'cuda'))

    def test_recovery_rejects_incomplete_and_failed_candidates(self):
        exe,_=self.candidate()
        (runtime.root()/'cuda.json').unlink()
        runtime.select('stems')
        with patch.object(runtime,'probe_interpreter'), patch.object(runtime,'invoke',side_effect=RuntimeError('missing DLL')), patch.object(runtime,'stream') as stream:
            with self.assertRaisesRegex(RuntimeError,'No compatible existing AI runtime'):
                runtime.recover('cuda')
            stream.assert_not_called()
        self.assertEqual(runtime.preference(),'stems')
        self.assertIsNone(runtime.installed('cuda'))
        (exe.parent/'verified.json').unlink()
        (exe.parent/'Lib/site-packages/scipy/_lib/array_api_compat/torch').mkdir(parents=True)
        self.assertFalse(runtime.recovery_candidates('cuda'))
        self.assertEqual(runtime.describe('cuda'),'AI packages not configured')

    def test_unregistered_package_metadata_candidate(self):
        directory=runtime.root()/'versions'/'cuda-interrupted'
        site=directory/'Lib/site-packages'; site.mkdir(parents=True)
        exe=directory/'python.exe'; exe.touch()
        for pin in [p+'+cu128' for p in runtime.TORCH]+list(runtime.AI)+[runtime.ORT['cuda']]:
            name,version=pin.split('==')
            meta=site/(name.replace('-','_')+'-'+version+'.dist-info'); meta.mkdir(); (meta/'METADATA').touch()
        self.assertEqual(runtime.recovery_candidates('cuda'),[(exe,True,False)])
        with patch.object(runtime,'probe_interpreter'), patch.object(runtime,'invoke'):
            self.assertEqual(runtime.recover('cuda'),exe)
        self.assertEqual(runtime.installed('cuda'),exe)

    def test_cached_verify_does_not_install_if_registration_missing(self):
        with patch.object(runtime,'install_candidate') as install:
            with self.assertRaisesRegex(RuntimeError,'No packages downloaded'):
                runtime.verify_cached('cuda')
            install.assert_not_called()

    def test_package_progress(self):
        p=ProgressState(); p.feed('Runtime: downloading CUDA PyTorch packages')
        label,percent=p.feed('Progress 524288 of 1048576')
        self.assertEqual(percent,50); self.assertIn('0.5/1.0 MiB',label)
        self.assertIsNone(p.feed('Installing collected packages: torch')[1])
