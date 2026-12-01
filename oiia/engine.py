"""Stem transcription, acoustic vowel matching and pitch-synchronous synthesis.
PSOLA and YIN approach adapted from the supplied song-sampler JS source.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json, math, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
from scipy import signal, fft, linalg, ndimage
import soundfile as sf
import mido

SR = 44100
AR = 16000
HOP = 160
DT = HOP / AR
SAMPLES = ('o', 'i', 'i2', 'a')
DEFAULT_GATE_DB = -22
DEFAULT_STYLE = 'varied'
STYLES = ('varied', 'acoustic', 'cycle')
SAMPLE_LABELS = {'o':'OO/OH', 'i':'EE (bee)', 'i2':'IH (kit)', 'a':'AA'}
ROOT = Path(__file__).resolve().parents[1]

def child_process_options():
    """Suppress console flashes only for the Windows desktop executable."""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" and os.environ.get("OIIA_PORTABLE") == "1" else {}

def require_binary(name):
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f'{name} is missing from PATH. Install FFmpeg (including ffplay for desktop playback).')
    return path

def decode(path, channels=2, sr=SR):
    cmd = [require_binary('ffmpeg'), '-nostdin', '-v', 'error', '-i', str(path), '-vn', '-map', '0:a:0', '-ac', str(channels), '-ar', str(sr), '-f', 'f32le', '-']
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **child_process_options())
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors='replace').strip())
    x = np.frombuffer(p.stdout, dtype='<f4').copy().reshape(-1, channels)
    if not len(x): raise ValueError(f'Empty audio: {path}')
    return np.nan_to_num(x, nan=0., posinf=0., neginf=0.)

def mono(x):
    if x.ndim == 1: return x
    y = x.mean(axis=1)
    # A badly out-of-phase stereo stem can cancel on downmix.
    if np.mean(y*y) < .1*np.max(np.mean(x*x, axis=0)):
        return x[:, np.argmax(np.mean(x*x,axis=0))]
    return y

def resample(x, a, b):
    g = math.gcd(a,b)
    return signal.resample_poly(x, b//g, a//g, axis=0).astype(np.float32) if a != b else x

def hz(m): return 440 * 2**((np.asarray(m)-69)/12)
def midi(f): return 69+12*np.log2(np.maximum(f,1e-9)/440)

def track(x, sr=SR, fmin=65, fmax=1200, gate_db=-30, threshold=.30):
    """FFT-accelerated fixed-window YIN; 10ms centered frames, voiced gating."""
    y = resample(mono(x),sr,AR)
    w=480; hi=int(np.ceil(AR/fmin)); lo=max(2,int(AR/fmax)); size=w+hi
    left=size//2
    padded=np.pad(y,(left,size))
    frames=np.lib.stride_tricks.sliding_window_view(padded,size)[::HOP][:math.ceil(len(y)/HOP)]
    n=len(frames); rms=np.empty(n); f0=np.zeros(n); quality=np.ones(n)
    nf=fft.next_fast_len(2*size)
    for start in range(0,n,512):
        z=np.asarray(frames[start:start+512],dtype=np.float64).copy()
        z-=z.mean(axis=1,keepdims=True)
        a=z[:,:w]; central=z[:,left-160:left+160]
        rms[start:start+len(z)]=np.sqrt(np.mean(central**2,axis=1))
        cor=fft.irfft(fft.rfft(z,nf,axis=1)*np.conj(fft.rfft(a,nf,axis=1)),nf,axis=1)[:,:hi+1]
        cs=np.pad(np.cumsum(z*z,axis=1),((0,0),(1,0)))
        d=np.maximum(cs[:,w:w+hi+1]-cs[:,:hi+1]+cs[:,w,None]-2*cor,0)
        cm=np.ones_like(d); cm[:,1:]=d[:,1:]*np.arange(1,hi+1)/np.maximum(np.cumsum(d[:,1:],axis=1),1e-15)
        for j,row in enumerate(cm):
            cand=np.flatnonzero(row[lo:hi]<.15)
            k=int(cand[0]+lo) if len(cand) else int(np.argmin(row[lo:hi])+lo)
            while k<hi-1 and row[k+1]<row[k]: k+=1
            aa,bb,cc=row[k-1:k+2]; den=aa-2*bb+cc
            delta=np.clip(.5*(aa-cc)/den,-.5,.5) if den>1e-10 else 0
            f0[start+j]=AR/(k+delta); quality[start+j]=bb
    loud=max(1e-5,float(np.percentile(rms,90))) if n else 1e-5
    ok=(rms>max(1e-5,loud*10**(gate_db/20))) & (quality<threshold)
    pitch=np.where(ok,midi(f0),np.nan)
    # Bridge only very short unvoiced holes bounded by compatible pitches.
    for j in range(1,n-1):
        if not np.isfinite(pitch[j]) and np.isfinite(pitch[j-1]) and np.isfinite(pitch[j+1]) and abs(pitch[j-1]-pitch[j+1])<2:
            pitch[j]=(pitch[j-1]+pitch[j+1])/2
    sm=pitch.copy()
    for j in np.flatnonzero(np.isfinite(pitch)):
        v=pitch[max(0,j-2):j+3]; sm[j]=np.nanmedian(v)
    for j in range(1,n-1):
        a,b,c=sm[j-1:j+2]
        if np.isfinite([a,b,c]).all() and abs(a-c)<1 and abs(abs(b-a)-12)<1.5: sm[j]=b-12*np.sign(b-a)
    return y,sm,rms,quality

# Sample and vocal envelopes: pre-emphasized LPC, not harmonic-bin matching.
BANDS=np.geomspace(250,4300,24)
OMEGA=2*np.pi*BANDS/AR
LPC_ORDER=18
LPC_BASIS=np.exp(-1j*np.outer(OMEGA,np.arange(LPC_ORDER+1)))

def envelope(z):
    z=np.asarray(z,dtype=float)
    if len(z)<32 or np.max(np.abs(z))<1e-6: return np.zeros(len(BANDS))
    z=signal.lfilter([1,-.95],[1],z)*np.hanning(len(z))
    r=signal.correlate(z,z,method='fft')[len(z)-1:len(z)+LPC_ORDER]
    r[0]+=max(r[0]*.001,1e-12)
    try: a=np.r_[1.,linalg.solve_toeplitz(r[:LPC_ORDER],-r[1:])]
    except (ValueError,np.linalg.LinAlgError): return np.zeros(len(BANDS))
    spec=-20*np.log10(np.maximum(np.abs(LPC_BASIS@a),1e-5))
    spec=ndimage.gaussian_filter1d(spec,.7)
    return (spec-spec.mean()) / max(spec.std(),2.)

def worker_count(workers=0):
    # Python per-event threads may lose to serial synthesis due to the GIL.
    # Auto is conservative; explicit values enable FFT and rendering workers.
    return workers or 1


def features(y,n,workers=1):
    """Batched LPC analysis with bounded memory and parallel FFT support."""
    p=np.pad(y,(240,240)); out=np.empty((n,len(BANDS)))
    frames=np.lib.stride_tricks.sliding_window_view(p,480)[::HOP][:n]
    window=np.hanning(480); nf=fft.next_fast_len(959)
    for start in range(0,n,512):
        raw=np.asarray(frames[start:start+512],dtype=np.float64)
        active=np.max(np.abs(raw),axis=1)>=1e-6
        z=signal.lfilter([1,-.95],[1],raw,axis=1)*window
        spec=fft.rfft(z,nf,axis=1,workers=workers)
        r=fft.irfft(np.abs(spec)**2,nf,axis=1,workers=workers)[:,:LPC_ORDER+1]
        r[:,0]+=np.maximum(r[:,0]*.001,1e-12)
        a=np.zeros_like(r); a[:,0]=1; err=r[:,0].copy()
        for k in range(1,LPC_ORDER+1):
            refl=-(r[:,k]+np.sum(a[:,1:k]*r[:,k-1:0:-1],axis=1))/np.maximum(err,1e-15)
            refl=np.clip(refl,-.999999,.999999)
            a[:,1:k]+=refl[:,None]*a[:,k-1:0:-1].copy(); a[:,k]=refl
            err*=1-refl*refl
        spec=-20*np.log10(np.maximum(np.abs(np.einsum('ij,kj->ik',a,LPC_BASIS)),1e-5))
        spec=ndimage.gaussian_filter1d(spec,.7,axis=1)
        spec=(spec-spec.mean(axis=1,keepdims=True))/np.maximum(spec.std(axis=1,keepdims=True),2.)
        spec[~active]=0; out[start:start+len(raw)]=spec
    return out

@dataclass
class Event:
    start: float
    end: float
    note: int
    sample: str
    pitch: list
    rms: list
    score: float=0.
    def __post_init__(self):
        if self.sample not in SAMPLES: raise ValueError('Unknown sample '+self.sample)

@dataclass
class Voice:
    audio: np.ndarray
    marks: np.ndarray
    periods: np.ndarray
    f0: float
    profiles: np.ndarray

def sample_voice(path):
    x,sr=sf.read(path,dtype='float32',always_2d=True); x=resample(mono(x),sr,SR)
    if len(x)<SR*.04: raise ValueError(f'Sample too short: {path}')
    y,p,r,q=track(x, fmin=100,fmax=1000,gate_db=-24,threshold=.45)
    valid=np.isfinite(p)
    if valid.sum()<3: raise ValueError(f'No reliable pitch in sample {path}')
    f=float(hz(np.nanmedian(p))); period=SR/f
    # Pitch marks follow a consistent peak using waveform correlation, as upstream.
    lp=signal.sosfiltfilt(signal.butter(2,min(f*1.5,1200),fs=SR,output='sos'),x)
    anchor=int(np.argmax(np.abs(lp))); marks=[anchor]
    def local_period(m):
        idx=int(np.clip(round(m/SR/DT),0,len(p)-1)); val=p[idx]
        return SR/float(hz(val)) if np.isfinite(val) and abs(val-np.nanmedian(p))<7 else period
    for direction in (1,-1):
        m=anchor; new=[]
        while True:
            per=local_period(m); est=round(m+direction*per); rad=max(2,round(.2*per)); half=round(.45*per)
            if est-rad-half<0 or est+rad+half>=len(x) or m-half<0 or m+half>=len(x): break
            ref=x[m-half:m+half+1]; cand=np.arange(est-rad,est+rad+1)
            seg=x[cand[:,None]+np.arange(-half,half+1)]
            score=(seg@ref)/(np.linalg.norm(seg,axis=1)+1e-9)
            k=int(cand[np.argmax(score)])
            if (k-m)*direction<=0: break
            new.append(k); m=k
        marks.extend(new)
    marks=np.array(sorted(set(marks)))
    energies=np.array([np.sqrt(np.mean(x[max(0,m-round(period/2)):m+round(period/2)]**2)) for m in marks])
    keep=marks[energies>=.12*energies.max()]
    if len(keep)>=4: marks=keep
    if len(marks)<3: raise ValueError(f'Not enough pitch marks: {path}')
    periods=np.clip(np.gradient(marks),.55*period,1.6*period)
    feat=features(y,len(p)); profiles=feat[valid & (r>=np.percentile(r[valid],25))]
    return Voice(x,marks,periods,f,profiles)

def load_bank(directory=ROOT/'samples'):
    return {s:sample_voice(Path(directory)/(s+'.wav')) for s in SAMPLES}

def costs(feat, bank):
    # Bound intermediate memory regardless of song length. Squared Euclidean distance.
    from scipy.spatial.distance import cdist
    result = np.empty((len(feat), len(SAMPLES)))
    for start in range(0, len(feat), 512):
        block = feat[start:start+512]
        for j, sample in enumerate(SAMPLES):
            dist = cdist(block, bank[sample].profiles, 'sqeuclidean') / feat.shape[1]
            k = min(3, dist.shape[1])
            result[start:start+len(block), j] = np.mean(np.partition(dist, k-1, axis=1)[:, :k], axis=1)
    return result


def vocal_gate(rms, gate_db):
    """RMS threshold: relative to strong vocals, above measured quiet floor.

    Cap the adaptive component so continuous singing is not mistaken for noise.
    A relative floor based on the peak also handles sparse vocals.
    """
    r = np.asarray(rms)
    if not r.size:
        return 0.001
    reference = max(float(np.percentile(r, 95)), .25 * float(r.max()), .001)
    noise = float(np.percentile(r, 20))
    return max(.001, reference * 10**(gate_db/20), min(noise * 4, reference * .20))


def adaptive_gate(rms, gate_db, uncertainty=None):
    """Local reference with a global quiet-floor guard; never use a global peak
    alone to decide whether a quiet verse is audible. All units are linear RMS.
    """
    r=np.asarray(rms,dtype=float)
    if not len(r): return r.copy()
    # An 810 ms neighborhood tracks changes in recorded vocal level.
    local=ndimage.maximum_filter1d(ndimage.median_filter(r,size=5,mode='nearest'),size=81,mode='nearest')
    noise=float(np.percentile(r,10))
    global_ref=max(float(np.percentile(r,90)),float(r.max())*.25,1e-5)
    # A stationary background is not automatically a quiet singer. When
    # the entire stem is quiet and continuous, cap the noise guard instead.
    guard=min(noise*2.5,global_ref*.12)
    base=local*10**(gate_db/20)
    if uncertainty is not None:
        # Strong periodic evidence can open the gate for quiet words even
        # beside a louder word. Require at least 40 ms of confident pitch.
        confident=ndimage.binary_opening(np.isfinite(uncertainty)&(uncertainty<=.20),structure=np.ones(4,dtype=bool))
        base=np.where(confident,base*.25,base)
    return np.maximum(1e-5,np.maximum(base,guard))


def backing_bleed(y, backing, n, strict=False):
    """Reject quiet copies of aligned backing audio, not just quiet sound.

    Compare both stereo channels and mid/side in short, centered windows.
    A high correlation alone is insufficient: the backing must dominate.
    This is evidence of bleed, not a general-purpose voice classifier.
    """
    reject=np.zeros(n,dtype=bool)
    if backing is None or not len(backing) or not n: return reject
    b=resample(np.asarray(backing),SR,AR)
    if b.ndim==1: b=b[:,None]
    if b.shape[1]==2: b=np.column_stack((b,b.mean(axis=1), (b[:,0]-b[:,1])*.5))
    size=640; half=size//2
    def frames(x):
        x=np.pad(x[:n*HOP],(half,half+max(0,n*HOP-len(x))))
        return np.lib.stride_tricks.sliding_window_view(x,size)[::HOP][:n]
    v=frames(y)
    for channel in b.T:
        w=frames(channel)
        for start in range(0,n,512):
            a=v[start:start+512].astype(np.float64); z=w[start:start+512].astype(np.float64)
            a-=a.mean(axis=1,keepdims=True); z-=z.mean(axis=1,keepdims=True)
            va=np.sum(a*a,axis=1); vb=np.sum(z*z,axis=1)
            corr=np.abs(np.sum(a*z,axis=1))/np.sqrt(np.maximum(va*vb,1e-20))
            reject[start:start+len(a)] |= (corr >= (.78 if strict else .88)) & (va <= vb*(.40 if strict else .25)**2) & (vb>1e-7)
    return reject


def phrase_gate(raw, r, q, gate_db, strict=False, bleed=None):
    """Separate the evidence needed to START a phrase from that to KEEP it.

    An isolated pitch hit cannot open the gate unless sufficiently strong;
    weak stationary leakage cannot bootstrap its own threshold in a pause.
    The hold threshold is lower and does not follow the local noise estimate
    upward during a sustained phrase.
    """
    r=np.asarray(r,dtype=float); q=np.asarray(q,dtype=float)
    ref=max(float(np.percentile(r,90)),.25*float(r.max()),1e-5)
    baseline=adaptive_gate(r,gate_db,q)
    local_noise=ndimage.percentile_filter(r,20,size=201,mode='nearest')
    # Leave quiet genuine phrases recoverable: noise guard is bounded relative
    # to strong vocals, while a stationary quiet floor cannot open the gate.
    onset=np.maximum.reduce([baseline, np.full(len(r),ref*(.025 if strict else .012)),
                             np.minimum(local_noise*(3.0 if strict else 2.0),ref*.10)])
    hold=np.maximum(ref*(.010 if strict else .004),baseline*.48)
    blocked=np.zeros(len(r),dtype=bool) if bleed is None else bleed
    valid=np.isfinite(raw)&np.isfinite(q)&~blocked
    seed=valid&(q<=(.27 if strict else .36))&(r>=onset)
    strong=valid&(q<=.48)&(r>=np.maximum(onset,ref*.22))
    def runs(mask, minimum):
        labels,count=ndimage.label(mask)
        lengths=np.bincount(labels,minlength=count+1); lengths[0]=0
        return lengths[labels]>=minimum
    confirmed=runs(seed,5 if strict else 4)|runs(strong,2)
    eligible=valid&(q<=.55)&(r>=hold)
    keep=ndimage.binary_propagation(confirmed,mask=eligible)
    return keep,onset,hold


def repair_subharmonics(y, pitch):
    """Repair octave-low F0 estimates only when the waveform repeats sooner.

    Both YIN and CREPE can choose twice or four times the true period. Test
    the reported period against its halves/quarters on accepted voiced frames.
    Require near-identical waveform repeats and persistence, not a global
    pitch range or a forced octave around the song's median.
    """
    p=np.asarray(pitch,dtype=float).copy()
    valid=np.flatnonzero(np.isfinite(p))
    if not len(valid): return p,0
    y=np.asarray(y,dtype=float)
    # Fixed 40 ms comparison, centered at each frame. Fractional sample lags
    # avoid quantization errors when testing high pitches. Bounded batches.
    width=640
    offsets=np.arange(width)-width//2
    pad=width//2+int(AR/30)+4
    z=np.pad(y,(pad,pad))
    shifts=np.zeros(len(p),dtype=np.int8)
    for start in range(0,len(valid),128):
        ids=valid[start:start+128]
        f=hz(p[ids]); periods=AR/np.clip(f,30,1200)
        centers=ids[:,None]*HOP+pad+offsets[None,:]
        def similarity(period):
            # Allow modest tracking error; compare the same time span for all
            # candidates. A true low note with odd harmonics will not repeat
            # at half its period, even if an overtone is louder than its F0.
            best=np.full(len(ids),-1.)
            for scale in (.985,1.,1.015):
                half=period[:,None]*scale/2
                a=centers-half; b=centers+half
                ai=np.floor(a).astype(int); bi=np.floor(b).astype(int)
                ai=np.clip(ai,0,len(z)-2); bi=np.clip(bi,0,len(z)-2)
                u=z[ai]+(a-ai)*(z[ai+1]-z[ai]); v=z[bi]+(b-bi)*(z[bi+1]-z[bi])
                u-=u.mean(axis=1,keepdims=True); v-=v.mean(axis=1,keepdims=True)
                energy=np.sum(u*u+v*v,axis=1)
                score=1-np.sum((u-v)**2,axis=1)/np.maximum(energy,1e-12)
                best=np.maximum(best,np.where(energy>1e-8,score,-1.))
            return best
        base=similarity(periods)
        for octave in (1,2):
            score=similarity(periods/(2**octave))
            eligible=(f*2**octave<=1200)&(score>=.94)&(score>=base-.025)
            shifts[ids[eligible]]=octave
    # A run of three matching octave decisions avoids chasing single-frame
    # changes in vowel timbre. Preserve silence and intentional pitch changes.
    for octave in (1,2):
        labels,count=ndimage.label(shifts==octave)
        lengths=np.bincount(labels,minlength=count+1); lengths[0]=0
        p[lengths[labels]>=3]+=12*octave
    return p,int(np.count_nonzero(np.isfinite(p)&(np.abs(p-pitch)>1)))


def articulation_boundaries(r, floor):
    """One boundary per genuine energy valley/re-attack, never per pitch step."""
    sm=ndimage.gaussian_filter1d(np.asarray(r,dtype=float),.7)
    peaks,_=signal.find_peaks(sm,distance=3)
    cuts=np.zeros(len(r),dtype=bool)
    for a,b in zip(peaks[:-1],peaks[1:]):
        if b-a>45: continue
        k=a+int(np.argmin(sm[a:b+1]))
        if k==a or k==b: continue
        if sm[k]<.48*min(sm[a],sm[b]) and sm[b]>floor[k]*1.2:
            # A sustained note's vibrato or a mild amplitude ripple isn't a new word.
            cuts[k]=True
    return cuts


def choose_sample(cost, events, start, style):
    """Acoustic match with bounded repetition; the classic cycle is explicit."""
    if style == 'cycle':
        return len(events) % len(SAMPLES)
    order = np.argsort(cost, kind='stable')
    if style == 'acoustic' or not events or start-events[-1].end > .45:
        return int(order[0])
    family = ('o', 'i', 'i', 'a')
    prior = events[-1].sample[0]
    recent = []
    boundary = start
    for event in reversed(events[-4:]):
        if boundary-event.end > .45:
            break
        recent.append(event.sample[0])
        boundary = event.start
    # Never allow more than two consecutive vowel families inside a phrase.
    # On an uncertain match, prefer a new family even before the limit.
    span = max(float(np.ptp(cost)), 1e-9)
    ranked = sorted(range(len(SAMPLES)), key=lambda j: (
        float(cost[j]) + (.15 * span if SAMPLES[j] == events[-1].sample else .04*span if family[j] == prior else 0), j))
    if len(recent) >= 2 and recent[:2] == [prior, prior]:
        ranked = [j for j in ranked if family[j] != prior]
    # If an entire vowel family has been absent for four events, give it
    # a turn. Pure acoustic mode is available for intentional repetitions.
    missing = set(family) - set(recent)
    if len(recent) == 4 and missing:
        ranked = [j for j in ranked if family[j] in missing]
    return ranked[0]


def analyze(vocal, bank, gate_db=DEFAULT_GATE_DB, min_ms=70, vowel_split=.8,
            progress=lambda s: None, mode='hybrid', backend='yin', device='auto',
            style=DEFAULT_STYLE, workers=1, gate_mode='auto', word_timing='auto', backing=None):
    from .neural import track as vocal_track
    if style not in STYLES:
        raise ValueError('Unknown syllable style')
    y, p, r, q = vocal_track(vocal, -100 if gate_mode!='manual' else max(-65,gate_db-12), backend, device, progress)
    if not len(r): raise ValueError('No voiced events found. Empty vocal analysis.')
    raw=p.copy()
    blocked=np.zeros(len(r),dtype=bool)
    if gate_mode in ('auto','strict'):
        blocked=backing_bleed(y,backing,len(r),gate_mode=='strict')
        keep,floor,hold=phrase_gate(raw,r,q,gate_db,gate_mode=='strict',blocked)
        p=np.where(keep,raw,np.nan)
        progress(f'Gate diagnostics: {int(blocked.sum())} backing-correlated frames rejected; {int(np.sum(np.isfinite(raw)&~keep))} pitch frames rejected; {int(keep.sum())} accepted (10 ms/frame).')
    else:
        floor=np.full(len(r),vocal_gate(r,gate_db)); hold=floor*.65
        p=np.where((r>=floor)&(q<=.55)&np.isfinite(q),raw,np.nan)
    progress(f'Vocal gate ({gate_mode}): {20*np.log10(max(1e-9,float(np.min(floor)))):.1f} to {20*np.log10(max(1e-9,float(np.max(floor)))):.1f} dBFS RMS onset; syllable style: {style}.')
    if not np.isfinite(p).any():
        raise ValueError('No voiced events found. Try lowering the gate or use a cleaner vocal stem.')
    p,corrected=repair_subharmonics(y,p)
    progress(f'Pitch diagnostics: {corrected} octave-low frames corrected (10 ms/frame).')
    progress('Matching vowel envelopes and detecting articulation…')
    feat = features(y, len(p), workers)
    c = costs(feat, bank)
    rapid = mode != 'singing'
    minimum = max(2, round(min_ms / 10))
    if rapid:
        minimum = min(minimum, 3 if mode == 'rap' else 4)
    c = ndimage.median_filter(c, size=(3 if rapid else 5, 1), mode='nearest')
    vowel = np.argmin(c, axis=1)
    from . import words
    word_ids=np.full(len(p),-1,dtype=int)
    if word_timing=='words' or (word_timing=='auto' and rapid and words.available(device)):
        try:
            word_ids=words.ownership(words.word_spans(y,device,progress),len(p),DT)
        except Exception as exc:
            if word_timing=='words': raise
            progress(f'Word timing unavailable ({exc}); using acoustic phrasing.')
    elif rapid:
        progress('Word timing: acoustic phrasing (install optional Whisper for estimated lexical boundaries).')
    # Detect actual amplitude valleys instead of spectral changes during slurs.
    onset = articulation_boundaries(r,floor)
    # Recover small within-phrase confidence dips, not pauses or noise-only runs.
    # Require strong anchors and energy above the original absolute noise floor.
    voiced=np.isfinite(p)
    valid = np.flatnonzero(voiced)
    strong_ref=max(float(np.percentile(r,90)),.25*float(r.max()),1e-5)
    for a, b in zip(valid[:-1], valid[1:]):
        gap=slice(a+1,b)
        # Strong voiced shoulders permit longer confidence dropouts; real
        # silence or backing-correlated frames must never be interpolated.
        loud_gap=(gate_mode!='manual' and min(r[a],r[b])>=strong_ref*.12 and np.all(r[gap]>=.35*min(r[a],r[b])))
        if 1 < b-a <= (10 if loud_gap else 6) and abs(p[a]-p[b]) < (12 if loud_gap and rapid else 8 if rapid else 5) and np.all(r[gap] >= hold[gap]) and np.all(q[gap] <= (.85 if loud_gap else .75)) and not np.any(blocked[gap]) and (loud_gap or not np.any(onset[gap])):
            p[a+1:b] = np.linspace(p[a], p[b], b-a+1)[1:-1]
    # A recognized word owns one vowel even across short internal consonants.
    # Bridge only within an estimated word, bounded by real voiced anchors.
    # Long unvoiced gaps stay silent in its amplitude envelope.
    env_r=r.copy()
    for a,b in zip(valid[:-1],valid[1:]):
        if 1<b-a and word_ids[a]>=0 and word_ids[a]==word_ids[b] and np.all(word_ids[a:b+1]==word_ids[a]):
            p[a+1:b]=np.linspace(p[a],p[b],b-a+1)[1:-1]
            env_r[a+1:b]=np.where((r[a+1:b]>=hold[a+1:b])&(q[a+1:b]<=.75)&~blocked[a+1:b],r[a+1:b],0.) if b-a<=14 else 0.
    # Suppress one-frame octave mistakes and jitter without snapping real notes.
    for j in range(1,len(p)-1):
        a,b,c0=p[j-1:j+2]
        if np.isfinite([a,b,c0]).all() and abs(a-c0)<1.5 and abs(b-(a+c0)/2)>7:
            p[j]=(a+c0)/2
    events = []
    i, n = 0, len(p)
    while i < n:
        if not np.isfinite(p[i]):
            i += 1
            continue
        start = i
        i += 1
        while i < n and np.isfinite(p[i]):
            # Word timestamps take precedence over spectral/pitch changes.
            if word_ids[i]!=word_ids[i-1] and (word_ids[i]>=0 or word_ids[i-1]>=0):
                break
            if i-start >= minimum and word_ids[i]<0:
                look=5
                if onset[i]:
                    break
                if not rapid:
                    recent=p[max(start,i-5):i]; future=p[i:min(n,i+look)]
                    fv=future[np.isfinite(future)]
                    jump=len(fv)>=3 and abs(np.median(fv)-np.median(recent))>1.0
                    old=vowel[max(start,i-look):i]; new=vowel[i:min(n,i+look)]
                    vchange=False
                    if len(new)==look and len(old)>=3 and vowel_split>0 and np.isfinite(future).all():
                        a=int(np.bincount(old,minlength=4).argmax()); b=int(np.bincount(new,minlength=4).argmax())
                        vchange=(a!=b and np.mean(old==a)>=.66 and np.mean(new==b)>=.66 and np.mean((feat[max(start,i-look):i].mean(0)-feat[i:i+look].mean(0))**2)>vowel_split)
                    if jump or vchange: break
            i += 1
        # Retain short voiced fragments in rap/hybrid, with their true timestamp.
        if i-start < (2 if rapid else minimum):
            continue
        mean = np.average(c[start:i], axis=0, weights=np.maximum(np.where(voiced[start:i],r[start:i],0.), 1e-9))
        best=choose_sample(mean,events,start*DT,style)
        events.append(Event(start*DT, min(i*DT, len(vocal)/SR),
            int(np.clip(np.rint(np.median(p[start:i])), 0, 127)), SAMPLES[best],
            p[start:i].tolist(), env_r[start:i].tolist(), float(np.min(np.delete(mean, best))-mean[best])))
    if not events:
        raise ValueError('No voiced events found. Try lowering the gate or use a cleaner vocal stem.')
    counts = {k: sum(e.sample == k for e in events) for k in SAMPLES}
    progress('Syllable counts: ' + ', '.join(f'{k}={v}' for k,v in counts.items()))
    return events

def pitch_octave(voice,target):
    shift=12*math.log2(max(30,target)/voice.f0)
    return max(-3,min(3,round(shift/12) if abs(shift)>6 else 0))


def adapted_voice(voice, target):
    """Pre-resample large transpositions so PSOLA grains never have wide gaps.

    Small pitch shifts still retain native formants. Extreme shifts trade some
    formant fidelity for continuous pulse coverage and the classic pitched cat.
    """
    octave=pitch_octave(voice,target)
    if not octave: return voice
    ratio=2.**octave
    up,down=(2**(-octave),1) if octave<0 else (1,2**octave)
    audio=signal.resample_poly(voice.audio,up,down).astype(np.float32)
    return Voice(audio,np.rint(voice.marks/ratio).astype(int),voice.periods/ratio,voice.f0*ratio,voice.profiles)


def render_event(e,voice,transpose=0,follow=True,reference_rms=None,*,fade=True,adapt=True):
    """Continuous phase PSOLA with bounded envelope smoothing."""
    n=max(1,round((e.end-e.start)*SR)); out=np.zeros(n); norm=np.zeros(n)
    contour=np.asarray(e.pitch,dtype=float) if follow else np.array([e.note],float)
    if len(contour)>2:
        contour=ndimage.median_filter(contour,size=3,mode='nearest')
    freq=np.clip(hz(contour+transpose),30,4000)
    if adapt: voice=adapted_voice(voice,float(np.median(freq)))
    marks=voice.marks; first,last=marks[0],marks[-1]; length=last-first
    attack=min(length*.3,.035*SR); release=min(length*.25,.03*SR)
    mid=max(1,length-attack-release); outmid=max(1,n-attack-release)
    sweeps=max(1,round(outmid*.5/mid)); sweeps+=1-sweeps%2
    # Compute pulse times in one pass rather than allocating/interpolating a
    # pitch array for every pitch mark. Include a trailing pulse for coverage.
    timeline=np.arange(n+int(SR/min(freq))+2)/SR/DT
    phase=np.r_[0.,np.cumsum(np.interp(timeline[:-1],np.arange(len(freq)),freq)/SR)]
    pulses=np.rint(np.interp(np.arange(int(phase[-1])+1),phase,np.arange(len(phase)))).astype(int)
    pos=np.minimum(pulses,n-1)
    if n<=length: src=first+pos*length/n
    else:
        ph=(pos-attack)/outmid*sweeps; u=ph%1
        src=np.where(pos<attack,first+pos,np.where(pos>=n-release,last-(n-pos),first+attack+mid*np.where(np.floor(ph)%2==0,u,1-u)))
    idx=np.clip(np.searchsorted(marks,src),1,len(marks)-1)
    idx-= (np.abs(marks[idx-1]-src)<np.abs(marks[idx]-src)).astype(int)
    windows={}
    source_axis=np.arange(len(voice.audio))
    target_periods=SR/np.interp(pulses/SR/DT,np.arange(len(freq)),freq)
    for ti,k,target_period in zip(pulses,idx,target_periods):
        c=int(marks[k]); half=max(2,round(voice.periods[k]))
        # A long glide can exceed the octave chosen from the event median.
        # Stretch the source grain only when coverage would otherwise fail.
        if target_period>half*1.35:
            expanded=max(half,round(target_period))
            a=max(-expanded,-ti); b=min(expanded,n-1-ti)+1
            if b>a:
                x=np.arange(a,b); source_x=c+x*half/expanded
                win=.5+.5*np.cos(np.pi*x/expanded)
                grain=np.interp(source_x,source_axis,voice.audio,left=0,right=0)
                out[ti+a:ti+b]+=grain*win; norm[ti+a:ti+b]+=win
            continue
        if half not in windows: windows[half]=.5+.5*np.cos(np.pi*np.arange(-half,half+1)/half)
        a=max(-half,-ti,-c); b=min(half,n-1-ti,len(voice.audio)-1-c)+1
        if b<=a: continue
        win=windows[half][a+half:b+half]
        out[ti+a:ti+b]+=voice.audio[c+a:c+b]*win; norm[ti+a:ti+b]+=win
    out/=np.maximum(norm,.20)
    rms=np.sqrt(np.mean(out*out)); out*=.14/max(rms,1e-6)
    env=np.asarray(e.rms,dtype=float); env=ndimage.gaussian_filter1d(env,1.2,mode='nearest')
    if reference_rms is None:
        level=float(np.median(env))
    else:
        # Bounded upward leveling of quiet accepted events, not raw noise.
        local_level=float(np.percentile(env,75))
        level=min(reference_rms,max(reference_rms*.04,local_level*2.0))
    env=env/max(level,1e-6)
    out*=np.clip(np.interp(np.arange(n)/SR/DT,np.arange(len(env)),env),0.,2.)
    if fade:
        f=min(n//5,round(.004*SR)); tail=min(n//5,round(.008*SR))
        if f: out[:f]*=np.linspace(0,1,f)
        if tail: out[-tail:]*=np.linspace(1,0,tail)
    return out.astype(np.float32)


def render(events,bank,length,offset=0,transpose=0,follow=True,progress=lambda s:None,workers=1):
    cat=np.zeros(length,dtype=np.float32)
    reference = float(np.percentile([r for e in events for r in e.rms], 75)) if events else 1.
    # Extend adjacent events by 5 ms at each shared boundary. Complementary
    # ramps preserve articulation without repeatedly fading to silence.
    spans=[]
    for i,e in enumerate(events):
        left=min(.005,(e.end-e.start)/4,(events[i-1].end-events[i-1].start)/4) if i and abs(e.start-events[i-1].end)<1/SR else 0.
        right=min(.005,(e.end-e.start)/4,(events[i+1].end-events[i+1].start)/4) if i+1<len(events) and abs(e.end-events[i+1].start)<1/SR else 0.
        spans.append((e,left,right))
    # Prepare transposed sample variants once, before workers start.
    variants={}
    for e,_,_ in spans:
        base=bank[e.sample]; target=float(hz(np.median(e.pitch) if follow else e.note))*2**(transpose/12)
        key=(e.sample,pitch_octave(base,target))
        if key not in variants: variants[key]=adapted_voice(base,target)
    def one(item):
        e,left,right=item
        ext=replace(e,start=e.start-left,end=e.end+right)
        # Fractional offsets keep F0 and amplitude aligned to the original event.
        times=np.arange(max(1,math.ceil((ext.end-ext.start)/DT)))*DT-left
        ext.pitch=np.interp(times,np.arange(len(e.pitch))*DT,e.pitch).tolist()
        ext.rms=np.interp(times,np.arange(len(e.rms))*DT,e.rms).tolist()
        base=bank[e.sample]; target=float(hz(np.median(e.pitch) if follow else e.note))*2**(transpose/12)
        y=render_event(ext,variants[e.sample,pitch_octave(base,target)],transpose,follow,reference,fade=False,adapt=False)
        a=min(len(y)//2,round((2*left if left else .004)*SR)); b=min(len(y)//2,round((2*right if right else .008)*SR))
        if a: y[:a]*=np.linspace(0,1,a)
        if b: y[-b:]*=np.linspace(1,0,b)
        return round((ext.start+offset)*SR),y
    progress(f'CPU synthesis: {workers} worker(s); {len(events)} events.')
    # Bounded batches avoid allocating all rendered phrases at once. Only the
    # main worker writes the shared mix buffer; output order is deterministic.
    from contextlib import nullcontext
    with (ThreadPoolExecutor(max_workers=workers) if workers>1 else nullcontext(None)) as pool:
        for begin in range(0,len(spans),max(16,workers*4)):
            batch=spans[begin:begin+max(16,workers*4)]
            for start,y in (pool.map(one,batch) if pool else map(one,batch)):
                a=max(0,start); b=min(length,start+len(y))
                if b>a: cat[a:b]+=y[a-start:b-start]
            progress(f'Synthesizing cat syllables {min(begin+len(batch),len(spans))}/{len(spans)}…')
    peak=float(np.max(np.abs(cat))) if len(cat) else 0.
    if peak>.98: cat*=.98/peak
    return cat

def blend(backing,cat,music_db=0,cat_db=0):
    n=max(len(backing),len(cat)); out=np.zeros((n,2),np.float32)
    out[:len(backing)]+=backing*10**(music_db/20); out[:len(cat)]+=cat[:,None]*10**(cat_db/20)
    peak=float(np.max(np.abs(out))) if len(out) else 0
    gain=min(1,.98/max(peak,1e-9)); out*=gain
    return out,gain

def save_audio(path,audio):
    path=Path(path); ext=path.suffix.lower()
    if ext not in ('.wav','.flac'): raise ValueError('Use .wav or .flac')
    sf.write(path,np.clip(audio,-1,1),SR,subtype='PCM_24')

def export_midi(path,events,offset=0,transpose=0,follow=True,bpm=120):
    """Absolute stem timing and monophonic pitch bends (12 or 24 semitones)."""
    if not 20<=bpm<=300: raise ValueError('BPM must be 20–300')
    mf=mido.MidiFile(type=1,ticks_per_beat=960); tempo=mido.bpm2tempo(bpm)
    t=mf.add_track('OIIA tempo grid'); t.append(mido.MetaMessage('set_tempo',tempo=tempo))
    t=mf.add_track('Cat vocal melody'); t.append(mido.Message('program_change',program=53))
    bend_range=24 if follow and any(np.max(np.abs(np.asarray(e.pitch)-e.note))>12 for e in events if e.pitch) else 12
    for cc,v in [(101,0),(100,0),(6,bend_range),(38,0),(101,127),(100,127)]: t.append(mido.Message('control_change',control=cc,value=v))
    messages=[]
    for e in events:
        a=max(0,e.start+offset); b=e.end+offset
        if b<=a: continue
        base=int(np.clip(e.note+transpose,0,127)); vel=int(np.clip(85*np.median(e.rms)/.12,35,120))
        messages.extend([(a,1,mido.MetaMessage('lyrics',text=e.sample)),(a,3,mido.Message('note_on',note=base,velocity=vel)),(b,0,mido.Message('note_off',note=base,velocity=0)),(b,1,mido.Message('pitchwheel',pitch=0))])
        if follow:
            p=np.asarray(e.pitch); start_index=max(0,round((a-e.start-offset)/DT))
            last=None
            for j in range(min(start_index,len(p)-1),len(p),2):
                ts=max(a,e.start+offset+j*DT)
                if ts>=b: break
                wheel=int(np.clip(round((p[j]+transpose-base)/bend_range*8192),-8192,8191))
                if wheel!=last: messages.append((ts,2,mido.Message('pitchwheel',pitch=wheel))); last=wheel
    prev=0
    for ts,_,msg in sorted(messages,key=lambda a:(a[0],a[1])):
        tick=round(mido.second2tick(ts,mf.ticks_per_beat,tempo)); t.append(msg.copy(time=max(0,tick-prev))); prev=tick
    mf.save(path)

def save_events(path,events,settings=None):
    Path(path).write_text(json.dumps({'settings':settings or {},'events':[asdict(e) for e in events]},indent=2,allow_nan=False),encoding='utf-8')
