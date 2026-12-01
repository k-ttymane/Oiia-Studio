"""Opt-in, per-user AI runtimes. No AI imports in the managed GUI process."""
from pathlib import Path
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import uuid
from .paths import data_root

APP = Path(__file__).resolve().parents[1]
MODES = ('cpu', 'cuda')
EXTERNAL = ('system', 'external')
ALL_MODES = (*MODES, *EXTERNAL)
TORCH = ('torch==2.11.0', 'torchvision==0.26.0', 'torchaudio==2.11.0')
CORE = ('numpy>=2,<3', 'scipy>=1.13,<2', 'soundfile>=0.12,<1', 'mido>=1.3,<2', 'Pillow>=10,<14')
AI = ('audio-separator==0.49.0', 'torchcrepe==0.0.24', 'openai-whisper==20250625')
ORT = {'cpu': 'onnxruntime==1.22.0', 'cuda': 'onnxruntime-gpu==1.22.0'}
# Bump when the runtime ABI or requirements change, not for ordinary app updates.
ABI = 'win-py311-ai-1'
PIP = 'pip==25.1.1'


def managed():
    return os.name == 'nt' and os.environ.get('OIIA_AI_WORKER') != '1'


def root():
    return data_root() / 'runtime'


def fingerprint(mode):
    return hashlib.sha256(json.dumps([ABI, PIP, mode, TORCH, AI, CORE, ORT[mode]], sort_keys=True).encode()).hexdigest()[:16]


def read_json(path):
    try:
        value = path.read_text(encoding='utf-8')
        result = json.loads(value)
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def preference():
    mode = read_json(root() / 'settings.json').get('mode')
    return mode if isinstance(mode,str) and mode in (*ALL_MODES, 'stems') else None


def select(mode):
    if mode not in (*ALL_MODES, 'stems'):
        raise ValueError('Invalid AI runtime mode')
    if mode != 'stems' and not installed(mode):
        raise RuntimeError('Install and verify this runtime first.')
    write_json(root() / 'settings.json', {'mode': mode})


def installed(mode):
    if mode in EXTERNAL:
        entry = read_json(root() / f'{mode}.json')
        exe = Path(entry.get('python') or '.')
        if entry.get('abi') != ABI or not exe.is_absolute() or not exe.is_file(): return None
        if exe.parent.name.lower() == 'scripts' and not (exe.parent.parent/'pyvenv.cfg').is_file(): return None
        if mode == 'system':
            from .system_cuda import nvcc_path
            if not nvcc_path(entry.get('toolkit') or '.'): return None
        return exe
    if mode not in MODES:
        return None
    entry = read_json(root() / f'{mode}.json')
    name = entry.get('directory', '')
    if not isinstance(name, str) or not name.startswith(mode + '-') or Path(name).name != name:
        return None
    if entry.get('fingerprint') != fingerprint(mode):
        return None
    directory = root() / 'versions' / name
    exe = directory / ('python.exe' if entry.get('portable') else 'Scripts/python.exe')
    if os.name != 'nt' and not entry.get('portable'):
        exe = directory / 'bin/python'
    if exe.is_file() and read_json(directory / 'verified.json').get('fingerprint') == fingerprint(mode):
        return exe
    return None


def recovery_candidates(mode):
    """Discover managed installations even if their registration was lost.

    Discovery is read-only and never executes an interpreter. A full native
    verification is required before publishing any recovered environment.
    """
    if mode not in MODES:
        return []
    versions = root() / 'versions'
    candidates = []
    for directory in sorted(versions.glob(mode + '-*')):
        # Only our own version directories, never a recursive system Python search.
        if not directory.is_dir() or directory.is_symlink() or directory.resolve().parent != versions.resolve():
            continue
        stamp = read_json(directory / 'verified.json')
        portable = (directory / 'python.exe').is_file()
        exe = directory / ('python.exe' if portable else ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
        if not exe.is_file() or exe.is_symlink() or not exe.resolve().is_relative_to(directory.resolve()):
            continue
        if not portable and not (directory / 'pyvenv.cfg').is_file():
            continue
        marked = stamp.get('fingerprint') == fingerprint(mode) and stamp.get('directory') == directory.name and stamp.get('portable') == portable
        # A missing stamp can occur after an interrupted installation. Inspect
        # exact package metadata (not folders named torch inside SciPy).
        site = directory / 'Lib' / 'site-packages'
        backend = 'cu128' if mode == 'cuda' else 'cpu'
        pins = [pin + '+' + backend for pin in TORCH] + list(AI) + [ORT[mode]]
        metadata = all((site / (name.replace('-', '_') + '-' + version + '.dist-info') / 'METADATA').is_file()
                       for name, version in (pin.split('==') for pin in pins))
        if marked or metadata:
            candidates.append((exe, portable, marked))
    # Prefer previously verified candidates; order is deterministic.
    return sorted(candidates, key=lambda item: (not item[2], str(item[0])))


def recover(mode, progress=print, cancel=None):
    """Verify and register an existing managed runtime, without invoking pip."""
    cancel = cancel or threading.Event()
    errors = []
    for exe, portable, _ in recovery_candidates(mode):
        if cancel.is_set(): raise RuntimeError('Runtime verification cancelled.')
        directory = exe.parent if portable else exe.parent.parent
        progress(f'Runtime: checking existing {mode.upper()} AI files: {directory} (no downloads)')
        try:
            if portable: probe_interpreter(exe, directory, progress, cancel)
            invoke(exe, ('verify', mode), progress, cancel)
        except (OSError, RuntimeError) as exc:
            if cancel.is_set(): raise RuntimeError('Runtime verification cancelled.') from exc
            errors.append(str(exc)); progress(f'Runtime candidate rejected: {exc}'); continue
        if cancel.is_set(): raise RuntimeError('Runtime verification cancelled.')
        stamp = {'fingerprint': fingerprint(mode), 'directory': directory.name, 'portable': portable}
        write_json(directory / 'verified.json', stamp)
        write_json(root() / f'{mode}.json', stamp)
        select(mode)
        progress('Runtime: existing AI installation recovered and verified. No packages downloaded.')
        return exe
    raise RuntimeError('No compatible existing AI runtime could be verified. No packages downloaded. ' + '; '.join(errors))


def resolve(device='auto', required=True):
    pref = preference()
    mode = pref if device == 'auto' else device
    if pref in (None, 'stems'):
        mode = 'stems'
    if pref in EXTERNAL and device in ('auto', 'cuda'):
        mode = pref
    exe = installed(mode)
    if not exe and required:
        raise RuntimeError('AI runtime not installed or outdated. Open AI Runtime, choose a runtime and install/verify it. Existing stems can use YIN and acoustic timing without AI.')
    return exe, 'cuda' if mode in EXTERNAL else mode


def describe(mode):
    if installed(mode):
        return 'Previously verified' if mode in EXTERNAL else 'Cached / verified'
    if mode in MODES and recovery_candidates(mode):
        return 'Existing AI files found; verification needed'
    if (root() / f'{mode}.json').exists():
        return 'Update or repair required'
    return 'AI packages not configured' if mode in MODES else 'Not configured'


def hardware():
    if os.name != 'nt':
        return 'NVIDIA detection is available on Windows.'
    # The portable launcher deliberately sanitizes PATH. Use trusted OS locations.
    candidates = [Path(os.environ.get('WINDIR', r'C:\Windows'))/'System32'/'nvidia-smi.exe',
                  Path(os.environ.get('ProgramFiles', r'C:\Program Files'))/'NVIDIA Corporation'/'NVSMI'/'nvidia-smi.exe']
    for path in candidates:
        if path.is_file():
            try:
                result = subprocess.run([str(path), '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                                        capture_output=True, text=True, timeout=5, **process_options())
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                pass
    return 'No NVIDIA GPU detected (or NVIDIA driver query unavailable).'


def process_options():
    return {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}


def child_env():
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'VIRTUAL_ENV'):
        env.pop(key, None)
    env.update(OIIA_AI_WORKER='1', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    return env


def terminate(child):
    if child.poll() is not None:
        return
    if os.name == 'nt':
        taskkill = Path(os.environ.get('WINDIR', r'C:\Windows'))/'System32'/'taskkill.exe'
        try:
            subprocess.run([str(taskkill), '/PID', str(child.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, **process_options())
        except (OSError, subprocess.TimeoutExpired):
            pass
    if child.poll() is None:
        child.kill()
    child.wait()


def stream(command, progress, cancel=None, env=None, cwd=None):
    """Forward actual child output; cancellation never publishes a candidate."""
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Runtime installation cancelled.')
    with subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace', bufsize=1,
                          env=env or child_env(), cwd=cwd, **process_options()) as child:
        lines = queue.Queue(maxsize=256)
        stop = threading.Event()
        def enqueue(value):
            while not stop.is_set():
                try:
                    lines.put(value, timeout=.1)
                    return
                except queue.Full:
                    pass
        def read():
            try:
                for line in child.stdout:
                    if stop.is_set(): break
                    enqueue(line.rstrip())
            finally:
                enqueue(None)
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        last_line = ''
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError('Runtime installation cancelled.')
                try:
                    line = lines.get(timeout=.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                if line:
                    last_line = line
                    progress(line)
            while child.poll() is None:
                if cancel is not None and cancel.wait(.1):
                    raise RuntimeError('Runtime installation cancelled.')
                if cancel is None:
                    try: child.wait(timeout=.1)
                    except subprocess.TimeoutExpired: pass
            if child.returncode:
                raise RuntimeError(f"AI subprocess failed (exit {child.returncode}): {last_line or 'no diagnostic output'}. See processing log.")
        finally:
            stop.set()
            terminate(child)
            reader.join(timeout=2)


def worker_command(exe, *args):
    extra = []
    # Verification uses its explicit candidate arguments, never a previous selection.
    if args and args[0] not in ('verify','verify-external') and preference() == 'system' and installed('system') == exe:
        extra = ['--system-toolkit', read_json(root()/'system.json')['toolkit']]
    return [str(exe), '-I', '-u', '-X', 'utf8', str(APP / 'oiia' / 'ai_worker.py'), *extra, *map(str, args)]


def verify_external(mode, exe, toolkit=None, progress=print, cancel=None):
    """Use only an explicitly selected, already installed Python. No pip calls."""
    if mode not in EXTERNAL: raise ValueError('Invalid existing runtime mode')
    exe = Path(exe).resolve(strict=True)
    if not exe.is_file() or exe.name.lower() != 'python.exe':
        raise RuntimeError('Saved GPU AI interpreter is missing. Use managed GPU AI instead.')
    if exe.parent.name.lower() == 'scripts' and not (exe.parent.parent/'pyvenv.cfg').is_file():
        raise RuntimeError('Saved AI virtual environment is incomplete (pyvenv.cfg missing). Use managed GPU AI instead.')
    if mode == 'system':
        if not toolkit: raise RuntimeError('Select an installed CUDA Toolkit directory.')
        toolkit = Path(toolkit).resolve(strict=True)
        from .system_cuda import nvcc_path
        if not nvcc_path(toolkit): raise RuntimeError('CUDA Toolkit compiler not found at that path (nvcc.exe missing). Browse to the actual Toolkit root.')
    else:
        toolkit = None
    progress('Runtime: verifying existing AI environment; no packages will be downloaded…')
    invoke(exe, ('verify-external', str(toolkit) if toolkit else ''), progress, cancel)
    if cancel is not None and cancel.is_set(): raise RuntimeError('Runtime verification cancelled.')
    write_json(root()/f'{mode}.json', {'abi':ABI,'python':str(exe),'toolkit':str(toolkit) if toolkit else ''})
    select(mode)
    progress('Runtime: existing environment verified and selected.')
    return exe


def reverify_saved(mode, progress=print, cancel=None):
    exe=installed(mode)
    if mode not in EXTERNAL or not exe:
        raise RuntimeError('Saved AI environment is unavailable. Select managed GPU or CPU AI.')
    entry=read_json(root()/f'{mode}.json')
    return verify_external(mode,exe,entry.get('toolkit'),progress,cancel)


def invoke(exe, args, progress, cancel=None):
    stream(worker_command(exe, *args), progress, cancel, cwd=exe.parent)


def download_cache():
    """Reuse an existing app cache first, otherwise the original Windows pip cache."""
    app_cache=data_root()/'downloads'
    if (app_cache/'http-v2').is_dir() or (app_cache/'http').is_dir() or (app_cache/'wheels').is_dir():
        return app_cache
    local=Path(os.environ['LOCALAPPDATA']) if os.environ.get('LOCALAPPDATA') else None
    original=local/'pip'/'Cache' if local else None
    if original and original.is_dir(): return original
    return app_cache


def probe_interpreter(exe, expected_prefix, progress, cancel=None):
    # Detect a venv redirector or accidental global Python BEFORE any package downloads.
    code = "import sys, pathlib, pip; p=pathlib.Path(sys.argv[1]).resolve(); assert sys.version_info[:2]==(3,11), sys.version; assert pathlib.Path(sys.prefix).resolve()==p, sys.prefix; assert pathlib.Path(pip.__file__).resolve().is_relative_to(p), pip.__file__; print('Bundled Python and pip verified: '+str(p))"
    stream([exe,'-I','-c',code,str(expected_prefix)],progress,cancel,cwd=exe.parent)


def create_interpreter(directory, progress, cancel):
    portable = os.environ.get('OIIA_PORTABLE') == '1'
    if portable:
        # Copy only the already-clean core interpreter, not Program Files itself.
        source = Path(sys.executable).resolve().parent
        if (source/'pyvenv.cfg').exists() or not (source/'python311.dll').is_file() or not (source/'Lib'/'os.py').is_file():
            raise RuntimeError('Bundled Python is incomplete. Repair OIIA Studio from its MSI; no external Python is needed.')
        def check_copy(src, dst):
            if cancel.is_set(): raise RuntimeError('Runtime installation cancelled.')
            return shutil.copy2(src, dst)
        shutil.copytree(source, directory, dirs_exist_ok=True, copy_function=check_copy,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        # pip build isolation needs PYTHONPATH in its build subprocesses.
        (directory / 'python311._pth').unlink(missing_ok=True)
        exe = directory / 'python.exe'
    else:
        stream([sys.executable, '-m', 'venv', str(directory)], progress, cancel)
        exe = directory / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not exe.is_file():
        raise RuntimeError('Private AI Python runtime was not created.')
    if portable: probe_interpreter(exe,directory,progress,cancel)
    return exe, portable


def verify_cached(mode, progress=print, cancel=None):
    exe = installed(mode)
    if not exe:
        raise RuntimeError('Saved AI runtime is unavailable. Reopen AI Runtime to check existing installations. No packages downloaded.')
    progress('Runtime: verifying cached dependencies (no download)…')
    invoke(exe, ('verify', mode), progress, cancel)
    if cancel is not None and cancel.is_set(): raise RuntimeError('Runtime verification cancelled.')
    select(mode)
    return exe


def install(mode, progress=print, cancel=None, repair=False):
    if mode not in MODES: raise ValueError('Choose CPU or CUDA')
    if os.name != 'nt' or sys.version_info[:2] != (3, 11):
        raise RuntimeError('Managed AI installation requires Windows x64 Python 3.11 (bundled in the MSI).')
    cancel = cancel or threading.Event()
    current = installed(mode)
    if current and not repair:
        progress('Runtime: verifying cached dependencies (no download)…')
        invoke(current, ('verify', mode), progress, cancel)
        if cancel.is_set(): raise RuntimeError('Runtime installation cancelled.')
        select(mode)
        return current
    base = root(); versions = base / 'versions'; versions.mkdir(parents=True, exist_ok=True)
    # One installer per user at a time. OS releases the byte lock on process exit.
    import msvcrt
    with (base / 'install.lock').open('a+b') as lock:
        lock.seek(0)
        try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc: raise RuntimeError('Another AI runtime installation is running.') from exc
        try:
            current = installed(mode)
            if current and not repair:
                invoke(current, ('verify', mode), progress, cancel)
                if cancel.is_set(): raise RuntimeError('Runtime installation cancelled.')
                select(mode); return current
            if not repair and recovery_candidates(mode):
                return recover(mode, progress, cancel)
            return install_candidate(mode, progress, cancel)
        finally:
            lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def install_candidate(mode, progress, cancel):
    """Called with the installer lock held. Publish only after verification."""
    base = root(); versions = base / 'versions'; versions.mkdir(parents=True, exist_ok=True)
    cache = download_cache(); cache.mkdir(parents=True, exist_ok=True)
    progress(f'Runtime: using package cache {cache}')
    needed = (12 if mode == 'cuda' else 5) * 1024**3
    if shutil.disk_usage(base).free < needed:
        raise RuntimeError(f'Allow at least {needed//1024**3} GiB free disk space for installation and caching.')
    directory = versions / f'{mode}-{uuid.uuid4().hex}'
    directory.mkdir()
    published = False
    try:
        progress('Runtime: preparing isolated Python environment…')
        exe, portable = create_interpreter(directory, progress, cancel)
        backend = 'cu128' if mode == 'cuda' else 'cpu'
        pins = [p + '+' + backend for p in TORCH]
        constraints = directory / 'constraints.txt'
        constraints.write_text('\n'.join([*pins, ORT[mode]])+'\n', encoding='ascii')
        pip = [exe, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-input', '--cache-dir', cache]
        stream([*pip, 'install', '--index-url', 'https://pypi.org/simple', PIP], progress, cancel, cwd=exe.parent)
        common = ['install', '--constraint', constraints, '--progress-bar', 'raw']
        progress(f'Runtime: downloading {mode.upper()} PyTorch packages (cached downloads reused)…')
        stream([*pip, *common, '--index-url', 'https://download.pytorch.org/whl/'+backend, *pins], progress, cancel, cwd=exe.parent)
        progress('Runtime: installing separator, pitch and word-timing dependencies…')
        extra = 'audio-separator['+('gpu' if mode=='cuda' else 'cpu')+']==0.49.0'
        stream([*pip, *common, '--index-url', 'https://pypi.org/simple', extra, *AI[1:], ORT[mode], *CORE], progress, cancel, cwd=exe.parent)
        stream([*pip, 'check'], progress, cancel, cwd=exe.parent)
        if portable:
            (directory / 'python311._pth').write_text('.\nDLLs\nLib\nLib/site-packages\nimport site\n', encoding='ascii')
        if portable: probe_interpreter(exe,directory,progress,cancel)
        progress('Runtime: running native inference verification…')
        invoke(exe, ('verify', mode), progress, cancel)
        if cancel.is_set(): raise RuntimeError('Runtime installation cancelled.')
        stamp = {'fingerprint': fingerprint(mode), 'directory': directory.name, 'portable': portable}
        write_json(directory / 'verified.json', stamp)
        write_json(base / f'{mode}.json', stamp)
        published = True
        select(mode)
        progress('Runtime: verified and ready. Previous runtime retained on disk.')
        return exe
    finally:
        if not published: shutil.rmtree(directory, ignore_errors=True)
