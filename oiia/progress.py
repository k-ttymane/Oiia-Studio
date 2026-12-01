"""Translate real worker status into stage progress (not a fabricated ETA)."""
import re
import time


# Translate only tqdm iteration rates, not byte transfer rates or seconds/iteration.
ITER_RATE = re.compile(r'(?<![\w.])(\d+(?:\.\d+)?)\s*it/s\b')


def display_rate(line):
    return ITER_RATE.sub(r'\1 oiias per second', str(line))


class ProgressState:
    def __init__(self):
        self.stage='Preparing'; self.percent=None; self.separating=False
        self.download_last=None; self.runtime_setup=False
        self.rate=None

    def feed(self,line):
        s=str(line); low=s.lower(); old_stage=self.stage
        if low.startswith('runtime:'):
            self.stage=s; self.percent=None; self.separating=False; self.runtime_setup=True; self.download_last=None
        elif 'starting separation process' in low or 'processing file:' in low:
            self.stage='Separating vocals / instrumental'; self.percent=0; self.separating=True
        elif 'loading model' in low:
            self.stage='Loading / downloading separation model'; self.percent=None; self.separating=False
        elif 'saving ' in low and 'stem' in low:
            self.stage='Writing separated stems'; self.percent=None
        elif 'using cached separated stems' in low:
            self.stage='Using cached stems'; self.percent=100
        elif 'decoding ' in low or 'hashing source' in low or 'analyzing original cat' in low:
            self.stage=('Reading source / hashing' if 'hashing source' in low else 'Decoding selected audio' if 'decoding ' in low else 'Analyzing cat sample bank'); self.percent=None; self.separating=False
        elif 'pitch backend:' in low:
            self.stage=s; self.percent=None
        elif 'word timing:' in low:
            self.stage='Word timing / articulation'; self.percent=None; self.separating=False
        elif 'matching vowel' in low:
            self.stage='Analyzing syllables and articulation'; self.percent=None
        elif 'mixing cat vocal' in low:
            self.stage='Mixing stereo audio'; self.percent=None
        elif 'encoding ' in low:
            self.stage='Encoding exports'; self.percent=None
        elif 'render complete:' in low or 'worker completed successfully' in low:
            self.stage='Finalizing'; self.percent=100
        if self.runtime_setup and (download:=re.fullmatch(r'Progress (\d+) of (\d+)',s.strip())):
            done,total=map(int,download.groups()); now=time.monotonic(); speed=''
            if self.download_last:
                previous,previous_total,then=self.download_last
                if total==previous_total and done>=previous and now>then:
                    speed=f' • {(done-previous)/(now-then)/1048576:.1f} MiB/s'
            self.download_last=(done,total,now)
            self.stage=f'Downloading package • {done/1048576:.1f}/{total/1048576:.1f} MiB'+speed if total else f'Downloading package • {done/1048576:.1f} MiB'+speed
            self.percent=min(100,100*done/total) if total else None
            return self.stage,self.percent
        if self.runtime_setup and ('installing collected packages' in low or 'building wheel' in low or 'successfully installed' in low):
            self.stage='Installing / resolving AI packages'; self.percent=None; self.download_last=None
        m=re.search(r'Synthesizing cat syllables\s+(\d+)/(\d+)',s)
        if m:
            done,total=map(int,m.groups()); self.stage=f'Synthesizing cat syllables ({done}/{total})'; self.percent=min(100,100*done/max(1,total))
        elif (m:=re.search(r'(\d{1,3})%\|',s)) and ('model' in self.stage.lower() or self.separating and self.stage.startswith('Separating')):
            self.percent=min(100,int(m.group(1)))
        if self.stage != old_stage:
            self.rate=None
        if self.separating and self.stage.startswith('Separating') and re.search(r'\d{1,3}%\|',s):
            rate=ITER_RATE.search(s)
            self.rate=display_rate(rate.group(0)) if rate else None
        label=self.stage + (' • '+self.rate if self.rate else '')
        return display_rate(label),self.percent
