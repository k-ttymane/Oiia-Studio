"""Build a relocatable Windows x64 app from a clean core-only OIIA venv.

No AI packages are bundled. The output is published only after the packaged launcher
passes a CPU render/export smoke test.
"""
from pathlib import Path
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo', 'custom-cat-loop.png')


def run(command, **kwargs):
    print('>', subprocess.list2cmdline([str(x) for x in command]), flush=True)
    subprocess.run([str(x) for x in command], check=True, **kwargs)


def copy_tree(source, dest, *, ignore=IGNORE):
    if not source.is_dir():
        raise RuntimeError(f'Missing required directory: {source}')
    print(f'Copying {source} -> {dest.name}', flush=True)
    shutil.copytree(source, dest, ignore=ignore, dirs_exist_ok=True)


def lib_ignore(directory, names):
    ignored = set(IGNORE(directory, names))
    # Only use site-packages from the venv, never the global installation.
    if Path(directory).resolve() == (Path(sys.base_prefix) / 'Lib').resolve():
        ignored.add('site-packages')
    return ignored


def copy_runtime(stage):
    base = Path(sys.base_prefix).resolve()
    runtime = stage / 'runtime'
    runtime.mkdir()
    for name in ('python.exe', 'python311.dll', 'python3.dll'):
        shutil.copy2(base / name, runtime / name)
    for path in base.glob('*.dll'):
        shutil.copy2(path, runtime / path.name)
    for path in base.iterdir():
        if path.is_file() and path.name.lower().startswith(('license', 'news')):
            shutil.copy2(path, runtime / path.name)
    copy_tree(base / 'DLLs', runtime / 'DLLs')
    copy_tree(base / 'tcl', runtime / 'tcl')
    copy_tree(base / 'Lib', runtime / 'Lib', ignore=lib_ignore)
    packages = Path(sysconfig.get_path('purelib')).resolve()
    if not packages.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('Expected the app-specific virtual environment site-packages')
    forbidden = ('torch', 'torchvision', 'torchaudio', 'torchcrepe', 'onnxruntime', 'audio_separator', 'whisper', 'nvidia')
    if any((packages / name).exists() for name in forbidden):
        raise RuntimeError('AI packages found in core build environment; recreate .venv-core.')
    # Editable installs are not portable. Refuse external .pth references rather
    # than silently building something that only runs on the original PC.
    for path in packages.glob('*.pth'):
        for line in path.read_text(encoding='utf-8-sig', errors='replace').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith(('import ', 'import\t')):
                if path.name == 'distutils-precedence.pth':
                    continue
                raise RuntimeError(f'Unsupported executable .pth file: {path.name}; use a clean app venv')
            if not (packages / line).resolve().is_relative_to(packages):
                raise RuntimeError(f'Nonportable package path in {path.name}: {line}')
    if list(packages.glob('*.egg-link')):
        raise RuntimeError('Editable packages found; build from a regular app venv')
    copy_tree(packages, runtime / 'Lib' / 'site-packages')
    # Windows' private path file disables registry, user-site and PYTHONPATH
    # discovery. Child processes using sys.executable get the same paths.
    (runtime / 'python311._pth').write_text('.\nDLLs\nLib\nLib/site-packages\n../app\nimport site\n', encoding='ascii')


def copy_ffmpeg(stage):
    dest = stage / 'bin'
    dest.mkdir()
    for name in ('ffmpeg', 'ffplay'):
        found = shutil.which(name)
        if not found:
            raise RuntimeError(f'{name} not found. Install a full FFmpeg build first.')
        source = Path(found).resolve(strict=True)
        shutil.copy2(source, dest / (name + '.exe'))
        # Shared FFmpeg builds may have native dependencies beside the binaries.
        for dll in source.parent.glob('*.dll'):
            target = dest / dll.name
            if not target.exists():
                shutil.copy2(dll, target)
            elif dll.read_bytes() != target.read_bytes():
                raise RuntimeError(f'Conflicting FFmpeg DLL: {dll.name}')
        for folder in (source.parent, source.parent.parent):
            for pattern in ('LICENSE*', 'COPYING*'):
                for notice in folder.glob(pattern):
                    if notice.is_file():
                        shutil.copy2(notice, dest / ('ffmpeg-' + notice.name))


def compile_launcher(stage):
    windows = Path(os.environ.get('WINDIR', r'C:\Windows'))
    csc = windows / 'Microsoft.NET' / 'Framework64' / 'v4.0.30319' / 'csc.exe'
    if not csc.is_file():
        raise RuntimeError('Windows .NET Framework C# compiler not found. Enable/install .NET Framework 4.8 and retry.')
    run([csc, '/nologo', '/target:winexe', '/platform:x64', '/optimize+',
         '/r:System.Windows.Forms.dll', '/win32icon:' + str(stage / 'app' / 'assets' / 'icon' / 'oiia-studio.ico'),
         '/out:' + str(stage / 'OIIA-Studio.exe'),
         ROOT / 'packaging' / 'Launcher.cs'])


def main():
    if os.name != 'nt' or sys.version_info[:2] != (3, 11) or struct.calcsize('P') != 8:
        raise RuntimeError('Build on Windows with the app Python 3.11 x64 venv.')
    if Path(sys.prefix).resolve() != (ROOT / '.venv-core').resolve():
        raise RuntimeError('Use this app folder’s .venv-core\\Scripts\\python.exe, not global Python.')
    dist = ROOT / 'dist'
    final = dist / 'OIIA Studio'
    if final.exists():
        raise RuntimeError(f'Output already exists: {final}. Rename it before building another copy.')
    # Fail early without altering a working installation.
    run([sys.executable, ROOT / 'packaging' / 'check_source.py'], cwd=ROOT)
    run([sys.executable, '-m', 'pip', 'check'], cwd=ROOT)
    run([sys.executable, '-m', 'oiia.preflight'], cwd=ROOT)
    dist.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.building-', dir=dist))
    try:
        copy_runtime(stage)
        copy_ffmpeg(stage)
        for name in ('oiia', 'samples', 'demo', 'assets'):
            copy_tree(ROOT / name, stage / 'app' / name)
        for name in ('README.md', 'RELEASE-CHECKS.md', 'INSTALL-MSI.md'):
            shutil.copy2(ROOT / name, stage / 'app' / name)
        shutil.copy2(ROOT / 'PORTABLE.md', stage / 'PORTABLE.md')
        compile_launcher(stage)
        # Start the actual launcher outside the source tree. Its environment
        # excludes the machine Python and FFmpeg paths. Tests run before publish.
        with tempfile.TemporaryDirectory(prefix='oiia-external-') as external:
            try:
                run([stage / 'OIIA-Studio.exe', '--self-test'], cwd=external)
            except subprocess.CalledProcessError:
                log = stage / 'build-smoke.log'
                if log.exists():
                    print(log.read_text(encoding='utf-8', errors='replace'), file=sys.stderr)
                    shutil.copy2(log, dist / 'build-failed.log')
                raise
        stage.rename(final)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f'\nBuild complete: {final / "OIIA-Studio.exe"}', flush=True)
    print('Keep the entire OIIA Studio folder together. You can now launch the EXE directly.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Build failed: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
