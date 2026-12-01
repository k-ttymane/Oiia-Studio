"""Local two-stem RoFormer adapter. Model inference is isolated in a child process."""
from pathlib import Path
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
from .engine import child_process_options
from .paths import data_root
from . import runtime

MODEL = 'model_bs_roformer_ep_317_sdr_12.9755.ckpt'
CACHE_VERSION = 'roformer-049-v1'


def cache_root():
    return data_root()


def separate_song(source, device='auto', progress=print):
    source = Path(source).resolve(strict=True)
    if device not in ('auto', 'cuda', 'cpu'):
        raise ValueError('Device must be auto, cuda or cpu')
    progress(f'Hashing source for stem cache: {source}')
    h = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    root = cache_root()
    key = hashlib.sha256(f'{CACHE_VERSION}:{MODEL}:{h.hexdigest()}'.encode()).hexdigest()
    cache = root / 'stems' / key
    vocals, music = cache / 'vocals.wav', cache / 'instrumental.wav'
    if vocals.is_file() and music.is_file():
        progress(f'Using cached separated stems for {source.name}: {cache}')
        return vocals, music
    if runtime.managed():
        exe, device = runtime.resolve(device)
    else:
        check_ai_dependencies()
        exe = None
    cache.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    with tempfile.TemporaryDirectory(prefix='split-', dir=cache.parent) as d:
        staging = Path(d)
        command = (runtime.worker_command(exe, 'separate', source, staging, root / 'models', device) if exe else
                   [sys.executable, '-u', '-m', 'oiia.separation', str(source), str(staging), str(root / 'models'), device])
        if exe: env = runtime.child_env()
        if device == 'cpu': env['CUDA_VISIBLE_DEVICES'] = '-1'
        # Keep module resolution stable for users launching from arbitrary directories.
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env,
                              cwd=exe.parent if exe else None,
                              **child_process_options()) as child:
            try:
                for line in child.stdout:
                    line = line.strip()
                    if line:
                        progress(line)
                if child.wait():
                    raise RuntimeError('Separation failed. See console/log; install AI dependencies and check CUDA/VRAM.')
            finally:
                if child.poll() is None:
                    child.kill(); child.wait()
        for name in ('vocals.wav', 'instrumental.wav'):
            if not (staging / name).is_file() or (staging / name).stat().st_size < 100:
                raise RuntimeError(f'Separator did not produce {name}')
        # Publish complete pairs only. Concurrent writers may reuse the winner.
        try:
            staging.rename(cache)
        except OSError:
            if not (vocals.is_file() and music.is_file()):
                raise
    return vocals, music


def check_ai_dependencies():
    missing = [name for name in ('torch', 'audio_separator') if importlib.util.find_spec(name) is None]
    if missing:
        if os.environ.get('OIIA_AI_WORKER') == '1':
            raise RuntimeError('Managed runtime is damaged; repair it from AI Runtime: ' + ', '.join(missing))
        if os.environ.get("OIIA_PORTABLE") == "1":
            raise RuntimeError(f"Portable package is incomplete: {', '.join(missing)}. Rebuild from the working CUDA source installation.")
        raise RuntimeError(f"Missing AI dependencies in {sys.executable}: {', '.join(missing)}. On Windows close Studio and run setup-windows.bat /cuda in this SAME folder (or repair-cuda.bat if the venv exists).")


def worker(source, output, models, device):
    check_ai_dependencies()
    import torch
    from audio_separator.separator import Separator
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but PyTorch cannot access an NVIDIA GPU.')
    sep = Separator(model_file_dir=models, output_dir=output, output_format='WAV',
                    normalization_threshold=1.0, amplification_threshold=0.0,
                    use_soundfile=True)
    actual = str(sep.torch_device)
    if device == 'cuda' and not actual.startswith('cuda'):
        raise RuntimeError(f'CUDA requested but separator selected {actual}')
    if device == 'cpu' and actual != 'cpu':
        raise RuntimeError(f'CPU requested but separator selected {actual}')
    print(f'Separation backend: {actual}; model: {MODEL}', flush=True)
    sep.load_model(model_filename=MODEL)
    sep.separate(source, custom_output_names={'Vocals': 'vocals', 'Instrumental': 'instrumental'})


if __name__ == '__main__':
    worker(*sys.argv[1:])
