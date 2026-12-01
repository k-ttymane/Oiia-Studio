import argparse
import sys
from pathlib import Path
from .pipeline import build, build_song, Settings
from .engine import STYLES

def main():
    p=argparse.ArgumentParser(prog='oiia',description='Replace vocals with the OIIA cat and mix with the instrumental.')
    sub=p.add_subparsers(dest='command')
    sub.add_parser('gui',help='Native desktop studio')
    runtime_parser=sub.add_parser('runtime',help='Manage optional Windows AI dependencies')
    runtime_parser.add_argument('action',choices=['status','install','repair','select'])
    runtime_parser.add_argument('runtime_mode',nargs='?',choices=['cpu','cuda','stems'])
    r=sub.add_parser('render',help='Render a song or two aligned stems')
    inputs=r.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--song'); inputs.add_argument('--vocals')
    r.add_argument('--instrumental')
    r.add_argument('--mode', choices=['singing','rap','hybrid'], default='hybrid')
    r.add_argument('--backend', choices=['auto','crepe','yin'], default='auto')
    r.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    r.add_argument('--output','-o',required=True,help='FLAC or WAV output')
    r.add_argument('--midi',help='MIDI path (defaults to output basename.mid)')
    r.add_argument('--backing-out',help='Optional unprocessed separated instrumental FLAC/WAV')
    r.add_argument('--cat-stem',help='Optional dry synthesized cat FLAC/WAV')
    r.add_argument('--events',help='Optional JSON transcription')
    r.add_argument('--offset',type=float,default=0,help='Delay cat vocal in seconds; negative advances it')
    r.add_argument('--transpose',type=int,default=0); r.add_argument('--quantize',action='store_true',help='Disable original expressive pitch contour')
    r.add_argument('--music-db',type=float,default=0); r.add_argument('--cat-db',type=float,default=0)
    r.add_argument('--gate-mode',choices=['auto','strict','manual'],default='auto')
    r.add_argument('--word-timing',choices=['auto','words','acoustic'],default='auto')
    r.add_argument('--gate-db',type=float,default=Settings().gate_db,help='Relative RMS gate; closer to zero rejects quieter vocals'); r.add_argument('--min-ms',type=int,default=70)
    r.add_argument('--vowel-split',type=float,default=.8,help='Singing mode: lower = more vowel boundaries; zero disables vowel splitting')
    r.add_argument('--bpm',type=float,default=120,help='MIDI tempo grid; does not change timing')
    r.add_argument('--style',choices=STYLES,default=Settings().style,help='Varied acoustic matching, pure acoustic, or fixed O-I-I2-A cycle')
    r.add_argument('--workers',type=int,default=0,help='CPU workers (0 = auto, max 32)')
    r.add_argument('--bank',default='sampler',help='sampler, automatic, or directory containing o/i/i2/a.wav')
    a=p.parse_args()
    if a.command in (None,'gui'):
        from .gui import launch
        launch(); return 0
    if a.command=='runtime':
        from . import runtime
        try:
            if a.action=='status':
                print('Selected:',runtime.preference()); print('CPU:',runtime.describe('cpu')); print('CUDA:',runtime.describe('cuda')); print('System CUDA:',runtime.describe('system')); print('Existing GPU AI:',runtime.describe('external'))
            elif a.action=='select': runtime.select(a.runtime_mode)
            else: runtime.install(a.runtime_mode,repair=a.action=='repair')
            return 0
        except Exception as exc:
            print(f'Runtime setup failed: {exc}',file=sys.stderr); return 1
    try:
        s=Settings(offset=a.offset,transpose=a.transpose,follow=not a.quantize,music_db=a.music_db,cat_db=a.cat_db,gate_db=a.gate_db,min_ms=a.min_ms,vowel_split=a.vowel_split,bpm=a.bpm,bank=a.bank,mode=a.mode,backend=a.backend,device=a.device,style=a.style,workers=a.workers,gate_mode=a.gate_mode,word_timing=a.word_timing)
        if bool(a.vocals) != bool(a.instrumental): raise ValueError('Provide both stems or --song alone')
        output=Path(a.output); midi=Path(a.midi) if a.midi else output.with_suffix('.mid')
        paths=[Path(x).resolve() for x in [output,midi,a.cat_stem,a.events,a.backing_out] if x]
        if len(set(paths))!=len(paths) or set(paths)&{Path(x).resolve() for x in [a.song,a.vocals,a.instrumental] if x}: raise ValueError('Output paths must be distinct and must not overwrite input stems')
        project=build_song(a.song,s) if a.song else build(a.vocals,a.instrumental,s)
        project.export(output,midi,a.cat_stem,a.events,a.backing_out)
        print(f'Exported {output} and {midi} ({len(project.events)} events; mix headroom {project.headroom:.3f}).')
        return 0
    except Exception as e:
        print(f'Error: {e}',file=sys.stderr); return 1

if __name__=='__main__': raise SystemExit(main())
