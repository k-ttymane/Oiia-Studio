"""Optional local word timing. Audio is never sent to an external service."""
import importlib.util
import math
import numpy as np
from .paths import data_root
from . import runtime
from pathlib import Path
import tempfile
import json


def available(device="auto"):
    if runtime.managed(): return runtime.resolve(device, required=False)[0] is not None
    return importlib.util.find_spec('whisper') is not None


def word_spans(y, device, progress):
    if runtime.managed():
        exe, actual = runtime.resolve(device)
        with tempfile.TemporaryDirectory(prefix='oiia-words-') as d:
            source,dest=Path(d)/'input.npy',Path(d)/'words.json'
            np.save(source,y,allow_pickle=False)
            runtime.invoke(exe, ('words',source,dest,actual),progress)
            return json.loads(dest.read_text(encoding='utf-8'))
    if not available():
        raise RuntimeError('Word timing requires Whisper. Run install-word-timing.bat in the source folder, then rebuild any portable EXE/MSI.')
    import torch
    import whisper
    actual = 'cuda' if device != 'cpu' and torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and actual != 'cuda':
        raise RuntimeError('CUDA requested for word timing but unavailable.')
    progress(f'Word timing: loading local Whisper small model on {actual} (first use downloads weights).')
    model = whisper.load_model('small', device=actual, download_root=str(data_root()/'models'/'whisper'))
    try:
        progress('Word timing: recognizing word boundaries locally…')
        result = model.transcribe(np.asarray(y, dtype=np.float32), word_timestamps=True,
                                  condition_on_previous_text=False, verbose=None, fp16=actual=='cuda')
    finally:
        del model
        if actual == 'cuda': torch.cuda.empty_cache()
    spans=[]
    for segment in result.get('segments', []):
        for word in segment.get('words', []):
            a,b=float(word['start']),float(word['end'])
            if math.isfinite(a) and math.isfinite(b) and b>a and word.get('word','').strip() and float(word.get('probability',0))>=.35:
                spans.append((a,b))
    progress(f'Word timing: {len(spans)} confident word intervals; uncovered vocals use acoustic phrasing.')
    return spans


def ownership(spans, n, dt):
    """Map estimated words to frames without overwriting an earlier word."""
    ids=np.full(n,-1,dtype=int)
    end=0
    for k,(a,b) in enumerate(sorted(spans)):
        if not math.isfinite(a) or not math.isfinite(b): continue
        lo=max(end,0,min(n,round(a/dt))); hi=max(0,min(n,round(b/dt)))
        if hi>lo:
            ids[lo:hi]=k; end=hi
    return ids
