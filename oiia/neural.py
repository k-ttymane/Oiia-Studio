"""Optional neural pitch tracker; no model is required for CPU YIN mode."""
import numpy as np
from . import engine as E
from . import runtime
from pathlib import Path
import tempfile


def track(vocal, gate_db, backend, device, progress):
    if backend == 'yin' or (backend == 'auto' and device == 'cpu'):
        progress('Pitch backend: CPU YIN')
        return E.track(vocal, gate_db=gate_db, threshold=.55 if gate_db<=-90 else .30)
    if runtime.managed():
        exe, actual = runtime.resolve(device, required=(backend == 'crepe' or device == 'cuda'))
        if not exe or (backend == 'auto' and actual == 'cpu'):
            progress('Pitch backend: CPU YIN (no GPU neural runtime selected)')
            return E.track(vocal, gate_db=gate_db, threshold=.55 if gate_db<=-90 else .30)
        with tempfile.TemporaryDirectory(prefix='oiia-pitch-') as d:
            source, dest = Path(d)/'input.npy', Path(d)/'output.npz'
            np.save(source, vocal, allow_pickle=False)
            runtime.invoke(exe, ('pitch', source, dest, gate_db, actual), progress)
            with np.load(dest, allow_pickle=False) as result:
                return tuple(result[k] for k in ('y','pitch','rms','quality'))
    try:
        import torch
        import torchcrepe
    except ImportError as exc:
        if backend == 'auto' and device != 'cuda':
            progress(f'Neural pitch unavailable ({exc}); using CPU YIN.')
            return E.track(vocal, gate_db=gate_db, threshold=.55 if gate_db<=-90 else .30)
        raise RuntimeError('Install AI dependencies to use CREPE.') from exc
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but PyTorch cannot access an NVIDIA GPU.')
    actual = 'cuda' if device != 'cpu' and torch.cuda.is_available() else 'cpu'
    if backend == 'auto' and actual == 'cpu':
        progress('Pitch backend: CPU YIN (select CREPE explicitly for neural CPU inference).')
        return E.track(vocal, gate_db=gate_db, threshold=.55 if gate_db<=-90 else .30)
    progress(f'Pitch backend: CREPE full on {actual}')
    y = E.resample(E.mono(vocal), E.SR, E.AR)
    n = (len(y) + E.HOP - 1) // E.HOP
    with torch.inference_mode():
        f, conf = torchcrepe.predict(torch.from_numpy(y.copy()).unsqueeze(0), E.AR,
            E.HOP, 50, 1200, model='full', batch_size=256, device=actual,
            return_periodicity=True, pad=True)
    f = f.squeeze(0).cpu().numpy()[:n]; conf = conf.squeeze(0).cpu().numpy()[:n]
    if len(f) != n or len(conf) != n:
        raise RuntimeError('CREPE returned unexpected frame count')
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (160, 320)), 320)[::E.HOP][:n]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    loud = max(1e-5, float(np.percentile(rms, 90)))
    voiced = (conf >= .25) & (rms > max(1e-5, loud * 10**(gate_db/20))) & np.isfinite(f) & (f > 0)
    return y, np.where(voiced, E.midi(f), np.nan), rms, 1-conf
