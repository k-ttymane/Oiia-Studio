"""Opt-in system CUDA checks. Never installs packages or modifies the OS."""
import ctypes
import os
from pathlib import Path
import re
import subprocess

# Keep DLL handles and search directory handles alive for the worker's lifetime.
_handles = []


def nvcc_path(toolkit):
    root = Path(toolkit)
    return next((p for p in (root/'bin'/'nvcc.exe', root/'bin'/'x64'/'nvcc.exe') if p.is_file()), None)


def registry_roots():
    if os.name != 'nt': return []
    import winreg
    roots = []
    # Explorer and already running shells can retain stale environment variables.
    for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'),
                      (winreg.HKEY_CURRENT_USER, 'Environment')):
        try:
            with winreg.OpenKey(hive,key) as handle:
                for i in range(winreg.QueryInfoKey(handle)[1]):
                    name,value,_ = winreg.EnumValue(handle,i)
                    if name.upper().startswith('CUDA_PATH') and isinstance(value,str):
                        roots.append(Path(os.path.expandvars(value)))
        except OSError: pass
    return roots


def toolkit_candidates():
    roots = [Path(v.strip('"')) for k,v in os.environ.items() if k.upper().startswith('CUDA_PATH') and v]
    roots.extend(registry_roots())
    base = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA GPU Computing Toolkit' / 'CUDA'
    roots.extend(base.glob('v*'))
    roots = list(dict.fromkeys(p.resolve() for p in roots if nvcc_path(p)))
    return sorted(roots,key=lambda p: tuple(map(int,re.findall(r'\d+',p.name))),reverse=True)


def toolkit_status(toolkit):
    # Standalone compiler check: no Torch import, no downloads, no DLL loads in GUI.
    if not toolkit: return 'No Toolkit path selected. Browse to your installed CUDA version.'
    nvcc = nvcc_path(toolkit)
    if not nvcc: return 'Toolkit compiler not found under selected directory (bin/nvcc.exe or bin/x64/nvcc.exe).'
    try:
        result = subprocess.run([str(nvcc),'--version'],capture_output=True,text=True,check=True,timeout=5,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        major,minor=version_from_nvcc(result.stdout+'\n'+result.stderr)
        dlls=any(any(d.glob('cudart64*.dll')) for d in (Path(toolkit)/'bin',Path(toolkit)/'bin'/'x64'))
        return f'CUDA Toolkit {major}.{minor} detected (nvcc verified). '+('Runtime DLL found; AI inference not yet verified.' if dlls else 'Runtime DLL not found; check Toolkit components.')
    except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
        return f'Toolkit compiler found, but version check failed: {exc}'


def version_from_nvcc(text):
    match = re.search(r'\brelease\s+(\d+)\.(\d+)\b', text, re.I)
    if not match:
        raise RuntimeError('nvcc did not report a CUDA Toolkit release.')
    return tuple(map(int, match.groups()))


def check_version(toolkit, torch_cuda):
    m = re.fullmatch(r'(\d+)\.(\d+)(?:\.\d+)?', str(torch_cuda))
    if not m:
        raise RuntimeError('Selected Python has no CUDA-enabled Torch build.')
    built = tuple(map(int,m.groups()))
    if built[0] != toolkit[0] or built > toolkit:
        raise RuntimeError(f'Torch was built for CUDA {torch_cuda}, but the selected system Toolkit is {toolkit[0]}.{toolkit[1]}. Select a compatible AI environment (or reuse the existing GPU environment separately).')


def cuda_library(name):
    return re.match(r'^(cudart|cublas|cufft|cusolver|cusparse|curand|nvrtc|nvjitlink|cupti|nvfatbin|nvblas|nvjpeg|nvtoolsext).*\.dll$',name,re.I) is not None


def audit_paths(paths, toolkit, require_blas=False):
    toolkit = Path(toolkit).resolve()
    cuda = [Path(p).resolve() for p in paths if cuda_library(Path(p).name)]
    if not any(p.name.lower().startswith('cudart') for p in cuda):
        raise RuntimeError('No dynamically loaded CUDA runtime DLL was observed.')
    if require_blas and not any(p.name.lower().startswith('cublas') for p in cuda):
        raise RuntimeError('No dynamically loaded cuBLAS DLL was observed after GPU matrix inference.')
    foreign = [p for p in cuda if not p.is_relative_to(toolkit)]
    if foreign:
        raise RuntimeError('CUDA DLLs were loaded outside the selected Toolkit, so system-only CUDA cannot be verified: ' + '; '.join(map(str,foreign)))
    return cuda


def loaded_modules():
    from ctypes import wintypes as w
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    p = ctypes.WinDLL('psapi', use_last_error=True)
    k.GetCurrentProcess.restype = w.HANDLE
    p.EnumProcessModules.argtypes = [w.HANDLE, ctypes.POINTER(w.HMODULE), w.DWORD, ctypes.POINTER(w.DWORD)]
    p.EnumProcessModules.restype = w.BOOL
    p.GetModuleFileNameExW.argtypes = [w.HANDLE, w.HMODULE, w.LPWSTR, w.DWORD]
    p.GetModuleFileNameExW.restype = w.DWORD
    process = k.GetCurrentProcess(); n = 1024
    while True:
        modules = (w.HMODULE*n)(); needed = w.DWORD()
        if not p.EnumProcessModules(process, modules, ctypes.sizeof(modules), ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value <= ctypes.sizeof(modules): break
        n = needed.value//ctypes.sizeof(w.HMODULE)+64
    paths = []
    for module in modules[:needed.value//ctypes.sizeof(w.HMODULE)]:
        buf = ctypes.create_unicode_buffer(32768)
        if not p.GetModuleFileNameExW(process,module,buf,len(buf)):
            raise ctypes.WinError(ctypes.get_last_error())
        paths.append(Path(buf.value))
    return paths


def prepare(toolkit):
    if os.name != 'nt': raise RuntimeError('System CUDA mode requires Windows.')
    toolkit = Path(toolkit).resolve(strict=True)
    nvcc = nvcc_path(toolkit)
    if not nvcc: raise RuntimeError(f'No nvcc.exe found under {toolkit}; select the actual CUDA Toolkit directory.')
    result = subprocess.run([str(nvcc),'--version'], capture_output=True,text=True,check=True,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW)
    ver = version_from_nvcc(result.stdout+'\n'+result.stderr)
    dirs = [d for d in (toolkit/'bin'/'x64',toolkit/'bin') if d.is_dir()]
    for d in dirs: _handles.append(os.add_dll_directory(str(d)))
    dlls = [p for d in dirs for p in d.glob('cudart64*.dll')]
    errors = []
    for dll in dlls:
        try:
            lib = ctypes.WinDLL(str(dll)); _handles.append(lib)
            value = ctypes.c_int()
            if lib.cudaRuntimeGetVersion(ctypes.byref(value)) != 0:
                raise RuntimeError('cudaRuntimeGetVersion failed')
            actual = (value.value//1000, (value.value%1000)//10)
            if actual != ver: raise RuntimeError(f'cudart version {actual} differs from nvcc {ver}')
            print(f'System CUDA Toolkit {ver[0]}.{ver[1]} verified: {dll}',flush=True)
            return ver
        except (OSError,RuntimeError) as exc: errors.append(str(exc))
    raise RuntimeError('No usable CUDA runtime DLL in selected Toolkit. '+ '; '.join(errors))


def audit(toolkit, ver, require_blas=False):
    import torch
    check_version(ver, torch.version.cuda)
    paths = loaded_modules()
    used = audit_paths(paths,toolkit,require_blas)
    print('System CUDA DLL paths verified: '+', '.join(map(str,used)),flush=True)
    for p in paths:
        if p.name.lower().startswith('cudnn'):
            print(f'cuDNN (separate AI dependency): {p}',flush=True)
