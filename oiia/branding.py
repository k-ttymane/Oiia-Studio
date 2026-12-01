"""Shared Windows shell identity and the supplied cat-badge window icon."""
from pathlib import Path
import os
from PIL import Image, ImageTk

APP_ID = 'OIIAStudio.Desktop'
ICON_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'icon'
WINDOW_SIZES = (16, 24, 32, 48, 64, 128)


def set_app_id():
    """Call before creating Tk windows so the shortcut and taskbar group match."""
    if os.name != 'nt':
        return
    import ctypes
    fn = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
    fn.argtypes = [ctypes.c_wchar_p]
    fn.restype = ctypes.c_long
    result = fn(APP_ID)
    if result < 0:
        # A shell integration failure must not prevent the audio app starting.
        print(f'Warning: could not set Windows AppUserModelID ({result:#x})', flush=True)


def apply_window_icon(root):
    with Image.open(ICON_DIR / 'oiia-studio.png') as image:
        source = image.convert('RGBA')
    images = [ImageTk.PhotoImage(source.resize((size, size), Image.Resampling.LANCZOS), master=root)
              for size in WINDOW_SIZES]
    root.iconphoto(True, *images)
    # Retain references for the lifetime of the window.
    root._oiia_icon_images = images
