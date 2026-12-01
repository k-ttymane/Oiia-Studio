"""Branding assets and source/portable/MSI wiring."""
import ast
import importlib.util
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from PIL import Image
from oiia.branding import APP_ID, ICON_DIR, WINDOW_SIZES

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('build_portable_branding', ROOT / 'packaging/build_portable.py')
B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(B)

class BrandingTests(unittest.TestCase):
    def test_icon_frames(self):
        with Image.open(ICON_DIR / 'oiia-studio.png') as png:
            self.assertEqual(png.size, (512, 512))
            with Image.open(ICON_DIR / 'oiia-studio-source.png') as source:
                self.assertEqual(png.tobytes(), source.convert('RGBA').resize((512,512), Image.Resampling.LANCZOS).tobytes())
            self.assertEqual(png.getchannel('A').getextrema(), (255, 255))
            r,g,b,a = png.getpixel((220,30))
            self.assertGreater(g, 200); self.assertLess(b, 60); self.assertEqual(a, 255)
        with Image.open(ICON_DIR / 'oiia-studio.ico') as ico:
            self.assertEqual(ico.ico.sizes(), {(s,s) for s in (16,20,24,32,40,48,64,96,128,256)})
            for size in ico.ico.sizes():
                frame=ico.ico.getimage(size).convert('RGBA')
                self.assertEqual(frame.size, size)
                self.assertEqual(frame.getchannel('A').getextrema(), (255,255))
                r,g,b,a = frame.getpixel((0,0))
                self.assertGreater(g, 200); self.assertLess(max(r,b), 60)
                with Image.open(ICON_DIR / 'oiia-studio.png') as source:
                    expected=source.resize(size, Image.Resampling.LANCZOS)
                    self.assertEqual(frame.tobytes(), expected.tobytes())

    def test_readme_links_and_screenshot(self):
        text=(ROOT/'README.md').read_text(encoding='utf-8')
        paths=re.findall(r'(?:src="|\]\()(assets/[^"\)]+)',text)
        self.assertEqual(set(paths), {'assets/readme/wordmark.png','assets/readme/banner.webp','assets/readme/screenshot.webp'})
        for rel in paths:
            with Image.open(ROOT/rel) as im: im.verify()
        with Image.open(ROOT/'assets/readme/screenshot.webp') as im:
            self.assertEqual(im.size,(1108,1066))

    def test_compiler_and_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            stage=Path(temp)/'stage'; stage.mkdir()
            windows=Path(temp)/'Windows'
            compiler=windows/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
            compiler.parent.mkdir(parents=True); compiler.touch()
            B.copy_tree(ROOT/'assets',stage/'app/assets')
            with patch.dict(B.os.environ,{'WINDIR':str(windows)}), patch.object(B,'run') as run:
                B.compile_launcher(stage)
            args=run.call_args.args[0]
            self.assertIn('/win32icon:'+str(stage/'app/assets/icon/oiia-studio.ico'),args)
            self.assertTrue((stage/'app/assets/icon/oiia-studio.ico').is_file())
        self.assertIn("('oiia', 'samples', 'demo', 'assets')",(ROOT/'packaging/build_portable.py').read_text(encoding='utf-8'))

    def test_shortcut_identity_and_icon(self):
        ns={'w':'http://wixtoolset.org/schemas/v4/wxs'}
        tree=ET.parse(ROOT/'packaging/Studio.wxs')
        shortcut=tree.find('.//w:Shortcut',ns)
        self.assertEqual(shortcut.get('Advertise'),'no')
        self.assertEqual(shortcut.get('Target'),'[#StudioExe]')
        prop=shortcut.find('w:ShortcutProperty',ns)
        self.assertEqual(prop.get('Key'),'System.AppUserModel.ID')
        self.assertEqual(prop.get('Value'),APP_ID)
        icon=tree.find('.//w:Icon',ns)
        self.assertEqual(shortcut.get('Icon'),icon.get('Id'))
        self.assertEqual(icon.get('SourceFile'),'$(var.Payload)\\OIIA-Studio.exe')
        arp=tree.find('.//w:Property[@Id="ARPPRODUCTICON"]',ns)
        self.assertEqual(arp.get('Value'),icon.get('Id'))

    def test_python_311_grammar(self):
        for folder in ('oiia','packaging','tests'):
            for path in (ROOT/folder).rglob('*.py'):
                ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path),feature_version=(3,11))

    def test_window_icon_images(self):
        import tkinter as tk
        from oiia.branding import apply_window_icon
        try: root=tk.Tk()
        except tk.TclError as exc: self.skipTest(str(exc))
        try:
            apply_window_icon(root)
            self.assertEqual(tuple(i.width() for i in root._oiia_icon_images),WINDOW_SIZES)
            root.update()
        finally: root.destroy()
