"""Entry point for the Windows portable runtime; never uses the system Python."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def self_test():
    import mido
    import numpy as np
    import soundfile as sf
    import tkinter as tk
    from .gui import Studio
    from .pipeline import Settings, build
    from .engine import ROOT, child_process_options
    root = ROOT.parent
    if Path(sys.executable).resolve() != (root / 'runtime' / 'python.exe').resolve():
        raise RuntimeError('Portable launcher used the wrong Python executable')
    if Path(sys.prefix).resolve() != (root / 'runtime').resolve():
        raise RuntimeError('Portable runtime resolved an external Python prefix')
    for module_name in ('numpy', 'scipy', 'soundfile', 'mido', 'PIL', 'pip'):
        import importlib
        module = importlib.import_module(module_name)
        if not Path(module.__file__).resolve().is_relative_to(root / 'runtime'):
            raise RuntimeError(f'{module_name} was loaded from outside the portable runtime')
    import importlib.util
    for name in ('torch','torchvision','torchaudio','onnxruntime','audio_separator','torchcrepe','whisper'):
        if importlib.util.find_spec(name) is not None:
            raise RuntimeError(f'Core payload unexpectedly contains {name}')
    for name in ('ffmpeg', 'ffplay'):
        expected = root / 'bin' / (name + '.exe')
        if Path(shutil.which(name) or '').resolve() != expected.resolve():
            raise RuntimeError(f'{name} did not resolve to the bundled binary')
        subprocess.run([str(expected), '-version'], check=True, stdout=subprocess.DEVNULL, **child_process_options())
    from .branding import set_app_id
    set_app_id()
    window = tk.Tk()
    try:
        window.withdraw()
        studio = Studio(window)
        if not getattr(window, "_oiia_icon_images", None):
            raise RuntimeError("Bundled app icon did not load")
        cat = studio.cat
        if len(cat.frames) < 2:
            raise RuntimeError('Bundled animation did not load: ' + str(cat.load_error))
        cat.start()
        window.update()
        cat.stop()
    finally:
        if 'studio' in locals():
            studio.close()
        else:
            window.destroy()
    # Test the same private-interpreter clone used by AI setup without downloads.
    from . import runtime
    import threading
    with tempfile.TemporaryDirectory(prefix='oiia-python-clone-') as clone:
        exe, portable = runtime.create_interpreter(Path(clone),print,threading.Event())
        if not portable: raise RuntimeError('AI setup did not use the bundled interpreter')
        (Path(clone)/'python311._pth').write_text('.\nDLLs\nLib\nLib/site-packages\nimport site\n',encoding='ascii')
        runtime.probe_interpreter(exe,Path(clone),print)
    with tempfile.TemporaryDirectory(prefix='oiia-smoke-') as tmp:
        dest = Path(tmp)
        p = build(ROOT / 'demo/synthetic-vocals.flac', ROOT / 'demo/instrumental.flac',
                  Settings(device='cpu', backend='yin', word_timing='acoustic'))
        p.export(dest / 'mix.flac', dest / 'mix.mid', dest / 'cat.flac')
        mixed, sr = sf.read(dest / 'mix.flac')
        if sr != 44100 or mixed.ndim != 2 or len(mixed) == 0 or not np.any(mixed):
            raise RuntimeError('Packaged FLAC smoke failed')
        if not p.events or not any(msg.type == 'note_on' and msg.velocity > 0
                                   for track in mido.MidiFile(dest / 'mix.mid').tracks for msg in track):
            raise RuntimeError('Packaged MIDI smoke failed')
    print('Packaged runtime, bundled FFmpeg, Tk animation and render/export passed.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        from .preflight import main as preflight
        sys.argv = [sys.argv[0]]
        if preflight():
            return 1
        self_test()
    else:
        from .gui import launch
        launch()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
