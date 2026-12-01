"""Packaging contract tests using fake source runtimes; no Windows binary claims."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('build_portable', Path(__file__).resolve().parents[1] / 'packaging/build_portable.py')
B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(B)


class PortableBuildTests(unittest.TestCase):
    def test_runtime_copy_uses_private_packages_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'base'
            venv = root / 'venv'
            site = venv / 'Lib/site-packages'
            for directory in (base / 'Lib/site-packages', base / 'DLLs', base / 'tcl', site):
                directory.mkdir(parents=True)
            for name in ('python.exe', 'python311.dll', 'python3.dll', 'vcruntime140.dll'):
                (base / name).write_bytes(b'fake runtime')
            (base / 'Lib/site-packages/global_only.py').write_text('')
            (base / 'Lib/stdlib.py').write_text('')
            (site / 'local_only.py').write_text('')
            stage = root / 'stage'
            stage.mkdir()
            with patch.object(B.sys, 'base_prefix', str(base)), patch.object(B.sys, 'prefix', str(venv)), patch.object(B.sysconfig, 'get_path', return_value=str(site)):
                B.copy_runtime(stage)
                runtime = stage / 'runtime'
                self.assertTrue((runtime / 'Lib/site-packages/local_only.py').exists())
                self.assertFalse((runtime / 'Lib/site-packages/global_only.py').exists())
                self.assertTrue((runtime / 'Lib/stdlib.py').exists())
                self.assertTrue((runtime / 'vcruntime140.dll').exists())
                self.assertEqual((runtime / 'python311._pth').read_text().splitlines(), ['.', 'DLLs', 'Lib', 'Lib/site-packages', '../app', 'import site'])
                self.assertFalse((runtime / 'pyvenv.cfg').exists())
                (site / 'torch').mkdir()
                dirty = root / 'dirty'; dirty.mkdir()
                with self.assertRaisesRegex(RuntimeError, 'AI packages found'):
                    B.copy_runtime(dirty)
                (site / 'torch').rmdir()
                (site / 'external.pth').write_text(str(root / 'not-portable'))
                other = root / 'other'
                other.mkdir()
                with self.assertRaisesRegex(RuntimeError, 'Nonportable package path'):
                    B.copy_runtime(other)

    def test_non_windows_build_fails_before_publishing(self):
        with patch.object(B.os, 'name', 'posix'):
            with self.assertRaisesRegex(RuntimeError, 'Build on Windows'):
                B.main()


if __name__ == '__main__':
    unittest.main()
