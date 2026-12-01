import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('build_msi',ROOT/'packaging/build_msi.py')
B=importlib.util.module_from_spec(spec); spec.loader.exec_module(B)

class MSIPayloadTest(unittest.TestCase):
    def test_shortcut_and_cabs(self):
        ns={'w':'http://wixtoolset.org/schemas/v4/wxs'}
        tree=ET.parse(ROOT/'packaging/Studio.wxs')
        self.assertEqual(tree.find('.//w:MediaTemplate',ns).get('EmbedCab'),'yes')
        shortcut=tree.find('.//w:Shortcut',ns)
        self.assertEqual(shortcut.get('Advertise'),'no')
        self.assertEqual(shortcut.get('Target'),'[#StudioExe]')
    def test_extracted_files_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'payload'; e=Path(tmp)/'extracted'; p.mkdir(); e.mkdir()
            (p/'foo').write_bytes(b'abc'); (e/'foo').write_bytes(b'abc')
            self.assertEqual(B.verify_extracted_payload(p,e),1)
            (e/'foo').write_bytes(b'abd')
            with self.assertRaisesRegex(RuntimeError,'differs'): B.verify_extracted_payload(p,e)
            (e/'foo').unlink()
            with self.assertRaisesRegex(RuntimeError,'missing'): B.verify_extracted_payload(p,e)
