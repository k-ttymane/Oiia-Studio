"""Build an upgrade-capable Windows MSI from the tested portable payload."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from oiia.paths import VERSION


def payload_files(root):
    return {p.relative_to(root): p for p in root.rglob('*')
            if p.is_file() and p.relative_to(root) != Path('build-smoke.log')
            and p.suffix.lower() != '.pyc'}


def verify_extracted_payload(payload, extracted):
    expected = payload_files(payload)
    for rel, source in expected.items():
        dest = extracted / rel
        if not dest.is_file() or dest.stat().st_size != source.stat().st_size:
            raise RuntimeError(f'MSI payload missing or truncated: {rel}')
        with source.open('rb') as a, dest.open('rb') as b:
            if hashlib.file_digest(a, 'sha256').digest() != hashlib.file_digest(b, 'sha256').digest():
                raise RuntimeError(f'MSI payload differs: {rel}')
    return len(expected)


def verify_msi_payload(msi, payload, log):
    # Administrative extraction is not a product installation or upgrade.
    # Inspect and launch the MSI's own payload, not just the input portable tree.
    with tempfile.TemporaryDirectory(prefix='oiia-msi-check-') as tmp:
        image = Path(tmp) / 'image'
        image.mkdir()
        msiexec = Path(os.environ['WINDIR']) / 'System32' / 'msiexec.exe'
        print('Extracting actual MSI payload for verification...', flush=True)
        subprocess.run([str(msiexec), '/a', str(msi), '/qn', '/norestart',
                        f'TARGETDIR={image}', '/L*v', str(log)], check=True)
        launchers = list(image.rglob('OIIA-Studio.exe'))
        if len(launchers) != 1:
            raise RuntimeError(f'Expected one extracted launcher, found {len(launchers)}')
        exe = launchers[0]
        count = verify_extracted_payload(payload, exe.parent)
        print(f'MSI payload verified: {count} files. Running extracted EXE self-test...', flush=True)
        try:
            subprocess.run([str(exe), '--self-test'], check=True, cwd=tmp)
        finally:
            smoke = exe.parent / 'build-smoke.log'
            if smoke.is_file():
                shutil.copy2(smoke, log.with_name('msi-extracted-smoke.log'))


def main():
    if os.name!='nt': raise RuntimeError('Build the MSI on Windows.')
    payload=ROOT/'dist'/'OIIA Studio'
    exe=payload/'OIIA-Studio.exe'
    # Never package an earlier portable build or a partially built runtime.
    installed=payload/'app'/'oiia'/'paths.py'
    if not exe.is_file() or not installed.is_file() or installed.read_bytes()!=(ROOT/'oiia'/'paths.py').read_bytes():
        raise RuntimeError(f'Build a fresh {VERSION} portable EXE with build-windows-exe.bat first.')
    wix=shutil.which('wix') or str(Path.home()/'.dotnet'/'tools'/'wix.exe')
    if not Path(wix).is_file(): raise RuntimeError('Install WiX 5: dotnet tool install --global wix --version 5.0.2')
    version=subprocess.check_output([wix,'--version'],text=True).strip()
    if not version.startswith('5.'): raise RuntimeError(f'Expected WiX 5.x, got {version}')
    dest=ROOT/'dist'/f'OIIA-Studio-{VERSION}-MSI'
    if dest.exists(): raise RuntimeError(f'Output already exists: {dest}')
    if sum(p.stat().st_size for p in payload_files(payload).values()) >= 1_800_000_000:
        raise RuntimeError('Core payload too large for a safe single-file MSI; check for accidentally bundled AI dependencies.')
    stage=Path(tempfile.mkdtemp(prefix='.msi-',dir=dest.parent))
    try:
        subprocess.run([str(exe),'--self-test'],check=True,cwd=stage)
        msi=stage/f'OIIA-Studio-{VERSION}-x64.msi'
        subprocess.run([wix,'build','-arch','x64','-d',f'Version={VERSION}','-d',f'Payload={payload}',str(ROOT/'packaging'/'Studio.wxs'),'-o',str(msi)],check=True,cwd=stage)
        if not msi.is_file(): raise RuntimeError('WiX did not produce an MSI')
        from oiia.updater import read_msi_properties
        from oiia.paths import UPGRADE_CODE
        props=read_msi_properties(msi)
        if props.get('ProductVersion')!=VERSION or props.get('UpgradeCode','').upper()!=UPGRADE_CODE:
            raise RuntimeError('MSI family/version check failed')
        if list(stage.glob('*.cab')): raise RuntimeError('Unexpected external CAB payload')
        verify_msi_payload(msi, payload, dest.parent / 'msi-extraction.log')
        shutil.copy2(ROOT / 'packaging' / 'install-with-log.ps1', stage / 'install-with-log.ps1')
        stage.rename(dest)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    print(f'MSI build complete: {dest}. Single-file MSI; administrative extraction and launch checked. Installation/upgrade must still be tested on Windows.')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'MSI build failed: {exc}',file=sys.stderr); raise SystemExit(1)
