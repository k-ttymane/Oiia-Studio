"""Shared CLI/desktop workflow. All times are seconds on the instrumental timeline."""
from dataclasses import dataclass
from pathlib import Path
from contextlib import ExitStack
import tempfile
import numpy as np
from . import engine as E

@dataclass
class Settings:
    offset: float = 0
    transpose: int = 0
    follow: bool = True
    music_db: float = 0
    cat_db: float = 0
    gate_db: float = E.DEFAULT_GATE_DB
    min_ms: int = 70
    vowel_split: float = .8
    bpm: float = 120
    bank: str = 'sampler'
    mode: str = 'hybrid'
    backend: str = 'auto'
    device: str = 'auto'
    style: str = E.DEFAULT_STYLE
    workers: int = 0
    gate_mode: str = 'auto'
    word_timing: str = 'auto'
    def validate(self):
        if self.gate_mode not in ('auto','strict','manual'): raise ValueError('Unknown gate mode')
        if self.word_timing not in ('auto','words','acoustic'): raise ValueError('Unknown word timing mode')
        if not isinstance(self.workers,int) or not 0<=self.workers<=32: raise ValueError("CPU workers must be 0 (auto) to 32")
        if not -60 <= self.offset <= 60: raise ValueError('Offset must be ±60 seconds')
        if not -12 <= self.transpose <= 12: raise ValueError('Transpose must be ±12 semitones')
        if not -60 <= self.music_db <= 12 or not -60 <= self.cat_db <= 12: raise ValueError('Gain must be -60 to +12 dB')
        if not -65 <= self.gate_db <= -5: raise ValueError('Gate must be -65 to -5 dB')
        if not 20 <= self.min_ms <= 500: raise ValueError('Minimum event must be 20–500 ms')
        if self.mode not in ('singing', 'rap', 'hybrid'): raise ValueError('Unknown analysis mode')
        if self.backend not in ('auto', 'yin', 'crepe'): raise ValueError('Unknown pitch backend')
        if self.style not in E.STYLES: raise ValueError('Unknown syllable style')
        if self.device not in ('auto', 'cuda', 'cpu'): raise ValueError('Unknown device')
        if not 0 <= self.vowel_split <= 10: raise ValueError('Vowel split must be 0–10')
        if not 20 <= self.bpm <= 300: raise ValueError('MIDI BPM must be 20–300')

def bank_for(name):
    if name == 'sampler': return E.load_bank()
    if name == 'automatic':
        # The original Automatic OIIAI render uses u/i/a; label u as o.
        d=E.ROOT/'samples'/'automatic'
        return {k:E.sample_voice(p) for k,p in {'o':d/'u.wav','i':d/'i.wav','i2':E.ROOT/'samples'/'i2.wav','a':d/'a.wav'}.items()}
    return E.load_bank(Path(name))

@dataclass
class Project:
    backing: np.ndarray
    vocal: np.ndarray
    bank: dict
    events: list
    settings: Settings
    cat: np.ndarray = None
    mix: np.ndarray = None
    headroom: float = 1
    def render(self, progress=print):
        self.settings.validate(); s=self.settings
        n=max(len(self.backing),1,round((max((e.end for e in self.events),default=0)+s.offset)*E.SR))
        self.cat=E.render(self.events,self.bank,n,s.offset,s.transpose,s.follow,progress,E.worker_count(s.workers))
        progress('Mixing cat vocal with selected stereo instrumental…')
        self.mix,self.headroom=E.blend(self.backing,self.cat,s.music_db,s.cat_db)
        progress(f'Mix gain is constant across the track: {20*np.log10(self.headroom):.2f} dB headroom. No backing-track ducking.')
        progress(f'Render complete: {len(self.mix)/E.SR:.2f}s, {len(self.events)} vocal events.')
        return self.mix
    def export(self, output, midi_path=None, cat_path=None, events_path=None, backing_path=None):
        if self.mix is None: raise ValueError('Render first')
        s=self.settings
        targets = [(output, lambda p: E.save_audio(p, self.mix)),
                   (midi_path, lambda p: E.export_midi(p, self.events,s.offset,s.transpose,s.follow,s.bpm)),
                   (cat_path, lambda p: E.save_audio(p,self.cat)),
                   (events_path, lambda p: E.save_events(p,self.events,vars(s))),
                   (backing_path, lambda p: E.save_audio(p,self.backing))]
        targets = [(Path(path).resolve(), writer) for path,writer in targets if path]
        if len({p for p,_ in targets}) != len(targets):
            raise ValueError('Export paths must be distinct')
        # Finish encoding all requested outputs before replacing any destination.
        # Renames are atomic per file, not a transaction across multiple files.
        with ExitStack() as stack:
            staged = []
            for path, writer in targets:
                directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.oiia-',dir=path.parent)))
                temp = directory / path.name
                writer(temp)
                staged.append((temp, path))
            for temp, path in staged:
                temp.replace(path)

def build(vocal_path, backing_path, settings, progress=print):
    settings.validate()
    progress(f'Decoding vocals: {vocal_path}')
    progress(f'Decoding instrumental: {backing_path}')
    vocal=E.mono(E.decode(vocal_path)); backing=E.decode(backing_path)
    progress(f'Analyzing cat sample bank: {settings.bank}'+(' (cleaned OO/EE/IH/AA)' if settings.bank == 'sampler' else '')+'…'); bank=bank_for(settings.bank)
    events=E.analyze(vocal,bank,settings.gate_db,settings.min_ms,settings.vowel_split,progress,settings.mode,settings.backend,settings.device,settings.style,E.worker_count(settings.workers),settings.gate_mode,settings.word_timing,backing=backing)
    progress(f'Found {len(events)} vocal events.'); p=Project(backing,vocal,bank,events,settings); p.render(progress)
    return p


def build_song(source, settings, progress=print):
    from .separation import separate_song
    settings.validate()
    vocals, backing = separate_song(source, settings.device, progress)
    return build(vocals, backing, settings, progress)
