import tempfile
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from oiia import runtime, system_cuda

class SystemCudaTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name); self.exe=self.base/'python.exe'; self.exe.touch()
        self.toolkit=self.base/'cuda'; (self.toolkit/'bin').mkdir(parents=True); (self.toolkit/'bin'/'nvcc.exe').touch()
        p=patch.object(runtime,'data_root',return_value=self.base); p.start(); self.addCleanup(p.stop)

    def test_release_and_compatibility(self):
        self.assertEqual(system_cuda.version_from_nvcc('Cuda compilation tools, release 13.5, V13.5.0'),(13,5))
        with self.assertRaises(RuntimeError): system_cuda.version_from_nvcc('CUDA Version: 13.5')
        system_cuda.check_version((13,5),'13.0')
        for version in ('12.8','13.6',None):
            with self.assertRaises(RuntimeError): system_cuda.check_version((13,5),version)

    def test_loaded_libraries(self):
        a=self.toolkit/'bin'/'cudart64_13.dll'; b=self.toolkit/'bin'/'cublas64_13.dll'
        self.assertEqual(system_cuda.audit_paths([a,b,self.base/'cudnn64_9.dll'],self.toolkit,True),[a,b])
        with self.assertRaisesRegex(RuntimeError,'outside'): system_cuda.audit_paths([a,self.base/'cublas64_13.dll'],self.toolkit,True)
        with self.assertRaisesRegex(RuntimeError,'cuBLAS'): system_cuda.audit_paths([a],self.toolkit,True)

    def test_verified_system_route_no_pip(self):
        with patch.object(runtime,'invoke') as call,patch.object(runtime,'install') as install:
            runtime.verify_external('system',self.exe,self.toolkit)
            call.assert_called_once(); self.assertEqual(call.call_args.args[1],('verify-external',str(self.toolkit)))
            install.assert_not_called()
        self.assertEqual(runtime.resolve('auto'),(self.exe,'cuda'))
        self.assertEqual(runtime.resolve('cuda'),(self.exe,'cuda'))
        self.assertIn('--system-toolkit',runtime.worker_command(self.exe,'pitch','x','y'))
        self.assertNotIn('--system-toolkit',runtime.worker_command(self.exe,'verify-external',str(self.toolkit)))
        (self.toolkit/'bin'/'nvcc.exe').unlink()
        self.assertIsNone(runtime.installed('system'))

    def test_failure_and_cancel_preserve_choice(self):
        runtime.select('stems')
        with patch.object(runtime,'invoke',side_effect=RuntimeError('inference failed')):
            with self.assertRaisesRegex(RuntimeError,'inference failed'): runtime.verify_external('system',self.exe,self.toolkit)
        self.assertEqual(runtime.preference(),'stems'); self.assertIsNone(runtime.installed('system'))
        cancel=threading.Event(); cancel.set()
        with patch.object(runtime,'invoke'):
            with self.assertRaisesRegex(RuntimeError,'cancelled'): runtime.verify_external('external',self.exe,cancel=cancel)
        self.assertEqual(runtime.preference(),'stems')

    def test_existing_gpu_route_and_missing_toolkit(self):
        with patch.object(runtime,'invoke') as call:
            runtime.verify_external('external',self.exe)
            self.assertEqual(call.call_args.args[1],('verify-external',''))
            self.assertEqual(runtime.resolve(),(self.exe,'cuda'))
            self.assertNotIn('--system-toolkit',runtime.worker_command(self.exe,'pitch'))
            with self.assertRaisesRegex(RuntimeError,'nvcc'): runtime.verify_external('system',self.exe,self.base)
            self.assertEqual(call.call_count,1)
        self.assertEqual(runtime.preference(),'external')

    def test_orphaned_venv_rejected_before_execution(self):
        scripts=self.base/'orphan'/'Scripts'; scripts.mkdir(parents=True)
        exe=scripts/'python.exe'; exe.touch()
        runtime.write_json(runtime.root()/'external.json',{'abi':runtime.ABI,'python':str(exe)})
        self.assertIsNone(runtime.installed('external'))
        with patch.object(runtime,'invoke') as invoke:
            with self.assertRaisesRegex(RuntimeError,'pyvenv.cfg missing'):
                runtime.verify_external('external',exe)
            invoke.assert_not_called()

    def test_cuda_detection_independent_of_ai(self):
        from types import SimpleNamespace
        (self.toolkit/'bin'/'nvcc.exe').unlink()
        x64=self.toolkit/'bin'/'x64'; x64.mkdir()
        (x64/'nvcc.exe').touch(); (x64/'cudart64_13.dll').touch()
        with patch.object(system_cuda,'registry_roots',return_value=[self.toolkit]), patch.dict(system_cuda.os.environ,{},clear=True):
            self.assertIn(self.toolkit,system_cuda.toolkit_candidates())
        with patch.object(system_cuda.subprocess,'run',return_value=SimpleNamespace(stdout='release 13.5, V13.5.0',stderr='')):
            self.assertIn('13.5 detected',system_cuda.toolkit_status(self.toolkit))
        self.assertIsNone(runtime.installed('system'))
        self.assertIn('not found',system_cuda.toolkit_status(self.base))
