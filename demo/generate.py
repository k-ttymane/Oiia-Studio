"""Generate an original synthetic vowel melody and stereo instrumental, no external music."""
from pathlib import Path
import numpy as np
import soundfile as sf
SR=44100
DIR=Path(__file__).resolve().parent

def voice(f, vowel, dur):
    formants={'o':[450,850,2400],'i':[300,2300,3000],'a':[750,1250,2500]}[vowel]
    t=np.arange(round(dur*SR))/SR
    phase=2*np.pi*np.cumsum(f*2**(.15*np.sin(2*np.pi*5*t)/12))/SR
    y=np.zeros_like(t)
    for k in range(1,int(6500/f)):
        amp=sum(np.exp(-.5*((k*f-fr)/bw)**2) for fr,bw in zip(formants,[100,150,250]))+.08
        y+=amp/k*np.sin(k*phase)
    env=np.minimum(1,t/.025)*np.minimum(1,(dur-t)/.035)
    return .24*y/max(np.max(np.abs(y)),1e-9)*env

def main():
    secs=8; n=SR*secs; v=np.zeros(n); backing=np.zeros((n,2)); seq=[(0.5,60,'o',.40),(1.,64,'i',.42),(1.5,67,'a',.92),(2.75,65,'o',.42),(3.25,64,'i',.42),(3.75,62,'i',.42),(4.25,60,'a',.88),(5.5,67,'o',.42),(6.,69,'i',.42),(6.5,72,'a',1.1)]
    for start,m,vowel,dur in seq:
        y=voice(440*2**((m-69)/12),vowel,dur); a=round(start*SR); v[a:a+len(y)]+=y
    for beat in range(16):
        a=round(beat*.5*SR); t=np.arange(min(round(.5*SR),n-a))/SR
        chord=([48,55,60,64] if beat<4 or 8<=beat<12 else [45,52,57,60] if beat<8 else [43,50,55,59]); env=np.minimum(1,t/.008)*np.exp(-6*t)*np.minimum(1,(.5-t)/.015)
        for j,m in enumerate(chord):
            f=440*2**((m-69)/12); y=(np.sin(2*np.pi*f*t)+.15*np.sin(2*np.pi*2*f*t))*env*.055
            backing[a:a+len(y),0]+=y*(1 if j%2 else .65); backing[a:a+len(y),1]+=y*(.65 if j%2 else 1)
        kick=.09*np.sin(2*np.pi*(50*t+2*(1-np.exp(-40*t))))*np.exp(-18*t)*np.minimum(1,t/.003)
        backing[a:a+len(t)]+=kick[:,None]
    sf.write(DIR/'synthetic-vocals.flac',v,SR,subtype='PCM_24'); sf.write(DIR/'instrumental.flac',backing,SR,subtype='PCM_24')
if __name__=='__main__':main()
