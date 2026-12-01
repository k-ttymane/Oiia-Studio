"""Explicit local MSI upgrades. No network feed or silent privileged updates."""
from pathlib import Path
import os
import subprocess
from .paths import VERSION, UPGRADE_CODE, data_root


def read_msi_properties(path):
    # Windows Installer's read-only database API; never execute the package
    # just to inspect its properties. Fixed queries, no user-controlled SQL.
    if os.name!='nt': raise RuntimeError('MSI installation is Windows-only')
    import ctypes as C
    from ctypes import wintypes as W
    m=C.WinDLL('msi.dll'); handle=W.UINT
    for name,args in [('MsiOpenDatabaseW',[W.LPCWSTR,C.c_void_p,C.POINTER(handle)]),('MsiDatabaseOpenViewW',[handle,W.LPCWSTR,C.POINTER(handle)]),('MsiViewExecute',[handle,handle]),('MsiViewFetch',[handle,C.POINTER(handle)]),('MsiRecordGetStringW',[handle,W.UINT,W.LPWSTR,C.POINTER(W.DWORD)]),('MsiCloseHandle',[handle])]:
        fn=getattr(m,name); fn.argtypes=args; fn.restype=W.UINT
    def check(code):
        if code: raise RuntimeError(f'Cannot inspect MSI (Windows Installer error {code}).')
    db=handle(); check(m.MsiOpenDatabaseW(str(path),None,C.byref(db)))
    values={}
    try:
        for key in ('UpgradeCode','ProductVersion','ProductName'):
            view=handle(); record=handle()
            check(m.MsiDatabaseOpenViewW(db,f"SELECT `Value` FROM `Property` WHERE `Property`='{key}'",C.byref(view)))
            try:
                check(m.MsiViewExecute(view,0)); check(m.MsiViewFetch(view,C.byref(record)))
                buf=C.create_unicode_buffer(1024); n=W.DWORD(len(buf)); check(m.MsiRecordGetStringW(record,1,buf,C.byref(n))); values[key]=buf.value
            finally:
                if record.value: m.MsiCloseHandle(record)
                m.MsiCloseHandle(view)
    finally: m.MsiCloseHandle(db)
    return values


def version_tuple(value):
    parts=str(value).split('.')
    if len(parts)!=3 or not all(p.isdecimal() for p in parts): raise ValueError('Invalid MSI version')
    return tuple(map(int,parts))


def validate_update(path):
    path=Path(path).resolve(strict=True)
    if path.suffix.lower()!='.msi' or not path.is_file(): raise ValueError('Choose an MSI file')
    props=read_msi_properties(path)
    if props.get('UpgradeCode','').upper()!=UPGRADE_CODE or props.get('ProductName')!='OIIA Studio':
        raise ValueError('This is not an OIIA Studio installer from this upgrade family.')
    version=props['ProductVersion']
    if version_tuple(version)<=version_tuple(VERSION): raise ValueError(f'Choose a newer installer than {VERSION}.')
    return version


def launch_update(path):
    # Visible Windows Installer UI/UAC. The family check is not signature or
    # authenticity verification: only open a package from a trusted source.
    validate_update(path)
    log=data_root()/'logs'/'msi-update.log'; log.parent.mkdir(parents=True,exist_ok=True)
    subprocess.Popen([str(Path(os.environ['WINDIR'])/'System32'/'msiexec.exe'),'/i',str(Path(path).resolve()),'/L*v',str(log),'/norestart'])
