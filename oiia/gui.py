"""Tk native UI. Worker thread does DSP; main thread owns widgets/playback."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, font as tkfont
from pathlib import Path
import threading, queue, tempfile, subprocess, time, os, traceback
import numpy as np
from dataclasses import replace
from . import engine as E
from .pipeline import Settings, build, build_song
from .cat import ProcessingCat, source_count
from .progress import ProgressState, display_rate
from .paths import data_root, VERSION
from .branding import apply_window_icon, set_app_id
from . import runtime
import shutil
from uuid import uuid4

class Studio:
    def __init__(self,root):
        self.root=root; root.title(f'OIIA Studio {VERSION} • Vocal Replacement')
        apply_window_icon(root)
        # Fit the user's preferred proportions without extending below the screen.
        sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
        width=min(1080,max(320,sw-48)); height=min(1020,max(320,sh-100))
        root.geometry(f'{width}x{height}'); root.minsize(min(950,width),min(820,height))
        self.project=None; self.loaded_paths=None; self.pending_paths=None; self.busy=False; self.dirty=False; self.jobs=queue.Queue(); self.proc=None; self.started=0; self.start_at=0; self.duration=0; self.drag=False; self.tmp=tempfile.TemporaryDirectory(prefix='oiia-'); self.preview=Path(self.tmp.name)/'preview.wav'
        self.song=tk.StringVar(); self.vocal=tk.StringVar(); self.music=tk.StringVar(); self.source_mode=tk.StringVar(value='song'); self.log_path=data_root()/'logs'/f'processing-{time.strftime("%Y%m%d-%H%M%S")}-{uuid4().hex[:8]}.log'; self.log_path.parent.mkdir(parents=True,exist_ok=True); self.status=tk.StringVar(value='Choose a full song or aligned stems.'); self.mode=tk.StringVar(value='Mix'); self.position=tk.DoubleVar(); self.clock=tk.StringVar(value='0:00 / 0:00'); self.fields={}; self.source_widgets=[]; self.source_radios=[]; self.setting_widgets=[]; self.rendered_source=tk.StringVar(value='Rendered source: none'); self.follow=tk.BooleanVar(value=True)
        self.progress_state=ProgressState()
        self.runtime_cancel=None
        body=ttk.Frame(root,padding=16); body.pack(fill='both',expand=True)
        # Reserve bottom space BEFORE packing the expanding notebook. Tk's pack
        # manager otherwise clips late-packed widgets when height is constrained.
        bottom=ttk.Frame(body); bottom.pack(side='bottom',fill='x')
        # Keep a usable notes/log pane even at high DPI: the upper controls
        # scroll vertically if their requested height exceeds the available area.
        upper=ttk.Frame(body); upper.pack(fill='x')
        upper_canvas=tk.Canvas(upper,highlightthickness=0,height=1)
        upper_scroll=ttk.Scrollbar(upper,orient='vertical',command=upper_canvas.yview)
        upper_canvas.configure(yscrollcommand=upper_scroll.set)
        upper_canvas.pack(side='left',fill='both',expand=True)
        top=ttk.Frame(upper_canvas); top_id=upper_canvas.create_window(0,0,window=top,anchor='nw')
        header=ttk.Frame(top,height=138); header.pack(fill='x',pady=(0,6)); header.pack_propagate(False)
        self.cat=ProcessingCat(header,x_pad=0,y_pad=0)
        titles=ttk.Frame(header); titles.pack(side='left',fill='both',expand=True,padx=(0,140))
        ttk.Label(titles,text='OIIA STUDIO',font=('TkDefaultFont',22,'bold')).pack(anchor='w')
        ttk.Label(titles,text='Vocal stem → acoustic vowel match → pitched cat → stereo remix').pack(anchor='w')
        ttk.Label(titles,textvariable=self.rendered_source,wraplength=690).pack(anchor='w',pady=(8,0))
        self.cat_button=ttk.Button(titles,text='Custom cat animation…',command=self.choose_cat); self.cat_button.pack(anchor='w',pady=(5,0)); self.setting_widgets.append((self.cat_button,'normal'))
        if os.name=='nt':
            update=ttk.Button(titles,text='Install update MSI…',command=self.install_update); update.pack(anchor='w',pady=(3,0)); self.setting_widgets.append((update,'normal'))
        if self.cat.load_error: self.status.set('Animation unavailable: '+self.cat.load_error)
        inputs=ttk.LabelFrame(top,text='Source audio (only the selected mode is used)',padding=8); inputs.pack(fill='x')
        for column,(label,mode) in enumerate([('Full song (AI separation)','song'),('Aligned stems (skip separation)','stems')]):
            radio=ttk.Radiobutton(inputs,text=label,variable=self.source_mode,value=mode)
            radio.grid(row=0,column=column,sticky='w'); self.source_radios.append(radio)
        for row,(label,var,mode) in enumerate([('Full song',self.song,'song'),('Acapella / vocals',self.vocal,'stems'),('Instrumental',self.music,'stems')],start=1):
            ttk.Label(inputs,text=label,width=19).grid(row=row,column=0,sticky='w')
            entry=ttk.Entry(inputs,textvariable=var); entry.grid(row=row,column=1,sticky='ew',padx=5,pady=3)
            browse=ttk.Button(inputs,text='Browse…',command=lambda v=var:self.choose(v)); browse.grid(row=row,column=2)
            self.source_widgets.append((mode,entry,browse))
        inputs.columnconfigure(1,weight=1)
        controls=ttk.LabelFrame(top,text='Analysis & mix settings',padding=8); controls.pack(fill='x',pady=8)
        specs=[('mode','Performance','hybrid'),('backend','Pitch tracker','auto'),('device','AI device','auto'),('bank','Sample bank','sampler'),('gate_db','Gate (dB rel.)',str(E.DEFAULT_GATE_DB)),('min_ms','Min event (ms)','70'),('vowel_split','Vowel split','0.8'),('offset','Vocal delay (s)','0'),('transpose','Transpose (st)','0'),('music_db','Music gain (dB)','0'),('cat_db','Cat gain (dB)','0'),('bpm','MIDI BPM','120'),('style','Syllable style',E.DEFAULT_STYLE),('workers','CPU workers (0=auto)','0'),('gate_mode','Vocal gate','auto'),('word_timing','Word timing','auto')]
        for i,(key,label,value) in enumerate(specs):
            var=tk.StringVar(value=value); self.fields[key]=var; r,c=divmod(i,3); c*=2
            ttk.Label(controls,text=label).grid(row=r,column=c,sticky='w',padx=3,pady=3)
            choices={'bank':['sampler','automatic'],'mode':['hybrid','rap','singing'],'backend':['auto','crepe','yin'],'device':['auto','cuda','cpu'],'style':list(E.STYLES),'gate_mode':['auto','strict','manual'],'word_timing':['auto','words','acoustic']}
            widget=ttk.Combobox(controls,textvariable=var,values=choices[key],state='readonly',width=12) if key in choices else ttk.Entry(controls,textvariable=var,width=12)
            widget.grid(row=r,column=c+1,sticky='ew',padx=(2,10)); controls.columnconfigure(c+1,weight=1); self.setting_widgets.append((widget,'readonly' if key in choices else 'normal'))
        follow=ttk.Checkbutton(controls,text='Follow original pitch bends / vibrato',variable=self.follow); follow.grid(row=6,column=0,columnspan=4,sticky='w',pady=5); self.setting_widgets.append((follow,'normal'))
        ttk.Label(controls,text='Auto: adaptive phrase gate. Strict: stronger bleed rejection. I = EE; I2 = IH.').grid(row=7,column=0,columnspan=6,sticky='w')
        bar=ttk.Frame(top); bar.pack(fill='x',pady=(0,8)); self.buttons=[]
        for text,command in [('Analyze & render',self.analyze),('Re-render edits / mix',self.rerender),('Export FLAC / WAV + MIDI',self.export),('Export cat stem',self.export_cat),('Export backing',self.export_backing)]:
            b=ttk.Button(bar,text=text,command=command); b.pack(side='left',padx=(0,6)); self.buttons.append(b)
        player=ttk.LabelFrame(top,text='Synchronized preview',padding=8); player.pack(fill='x')
        line=ttk.Frame(player); line.pack(fill='x'); ttk.Button(line,text='Play / resume',command=self.play).pack(side='left'); ttk.Button(line,text='Pause',command=self.pause).pack(side='left',padx=4); ttk.Button(line,text='Stop',command=self.stop).pack(side='left'); ttk.Combobox(line,textvariable=self.mode,values=['Mix','Cat solo','Instrumental','Original vocal'],state='readonly',width=16).pack(side='left',padx=8); ttk.Label(line,textvariable=self.clock).pack(side='right')
        self.seek=ttk.Scale(player,from_=0,to=1,variable=self.position); self.seek.pack(fill='x',pady=(7,0)); self.seek.bind('<ButtonPress-1>',self.seek_start); self.seek.bind('<ButtonRelease-1>',self.seek_end)
        tabs=ttk.Notebook(body); tabs.pack(fill='both',expand=True,pady=6)
        notes=ttk.Frame(tabs,padding=6); tabs.add(notes,text='Detected notes / syllables')
        logs=ttk.Frame(tabs,padding=6); tabs.add(logs,text='Live processing log'); self.tabs=tabs; self.logs_tab=logs
        logbar=ttk.Frame(logs); logbar.pack(fill='x')
        ttk.Button(logbar,text='Save full log…',command=self.save_log).pack(side='left')
        ttk.Label(logbar,text='Session log • last 3000 lines shown').pack(side='left',padx=8)
        self.log_text=tk.Text(logs,height=7,wrap='none',state='disabled',font=('Consolas',10),bg='#152033',fg='#e4edf9')
        log_scroll=ttk.Scrollbar(logs,orient='vertical',command=self.log_text.yview); self.log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side='right',fill='y'); self.log_text.pack(fill='both',expand=True)
        cols=('start','end','note','sample','margin'); self.table=ttk.Treeview(notes,columns=cols,show='headings',height=9,selectmode='browse'); scroll=ttk.Scrollbar(notes,orient='vertical',command=self.table.yview); self.table.configure(yscrollcommand=scroll.set)
        for col,label in zip(cols,['Start (s)','End (s)','MIDI note','Cat syllable','Match margin']): self.table.heading(col,text=label); self.table.column(col,width=100,anchor='center')
        self.table.pack(side='left',fill='both',expand=True); scroll.pack(side='right',fill='y'); self.table.bind('<<TreeviewSelect>>',self.selected)
        edit=ttk.Frame(bottom); edit.pack(fill='x'); self.edit_sample=tk.StringVar(value='o'); self.edit_note=tk.StringVar(value='60'); ttk.Label(edit,text='Syllable').pack(side='left'); ttk.Combobox(edit,textvariable=self.edit_sample,values=E.SAMPLES,state='readonly',width=5).pack(side='left',padx=5); ttk.Label(edit,text='MIDI note').pack(side='left'); ttk.Entry(edit,textvariable=self.edit_note,width=6).pack(side='left',padx=5); ttk.Button(edit,text='Apply to selected',command=self.apply).pack(side='left'); ttk.Button(edit,text='Delete selected',command=self.delete).pack(side='left',padx=5); ttk.Button(edit,text='Jump to note',command=self.jump).pack(side='left')
        self.stage_text=tk.StringVar(value='Ready')
        self.progress_font=tkfont.Font(root=root,font=('TkDefaultFont',10,'bold'))
        self.progress_canvas=tk.Canvas(bottom,height=max(24,self.progress_font.metrics('linespace')+8),highlightthickness=0,bg='#334155'); self.progress_canvas.pack(fill='x',pady=(6,0))
        self.progress_canvas.bind('<Configure>',lambda _:self.draw_progress())
        self.progress_percent=0; self.progress_tick=0
        footer=ttk.Frame(bottom); footer.pack(fill='x',pady=(4,0))
        ttk.Button(footer,text=f'About • {VERSION}',command=self.about).pack(side='right')
        if runtime.managed():
            self.runtime_button=ttk.Button(footer,text='AI Runtime…',command=self.runtime_dialog)
            self.runtime_button.pack(side='right',padx=4); self.setting_widgets.append((self.runtime_button,'normal'))
        self.cancel_runtime_button=ttk.Button(footer,text='Cancel runtime setup',command=self.cancel_runtime,state='disabled')
        self.cancel_runtime_button.pack(side='right',padx=4)
        self.cancel_runtime_button.pack_forget()
        ttk.Label(footer,textvariable=self.status,wraplength=760).pack(side='left',fill='x',expand=True)
        def fit_upper(_event=None):
            requested=top.winfo_reqheight()
            # The notebook gets at least 110 px; the footer never gets clipped.
            available=max(1,body.winfo_height()-32-bottom.winfo_reqheight()-122)
            height=min(requested,available)
            if int(upper_canvas.cget('height'))!=height:
                upper_canvas.configure(height=height)
            if requested>height and not upper_scroll.winfo_manager():
                upper_scroll.pack(side='right',fill='y',before=upper_canvas)
            elif requested<=height and upper_scroll.winfo_manager():
                upper_scroll.pack_forget()
            upper_canvas.configure(scrollregion=(0,0,upper_canvas.winfo_width(),requested))
        def fit_width(event):
            upper_canvas.itemconfigure(top_id,width=event.width)
            fit_upper()
        top.bind('<Configure>',fit_upper)
        bottom.bind('<Configure>',fit_upper)
        body.bind('<Configure>',fit_upper)
        upper_canvas.bind('<Configure>',fit_width)
        self.upper_canvas=upper_canvas
        self.set_buttons(); self.poll_timer=root.after(100,self.poll); root.protocol('WM_DELETE_WINDOW',self.close)
        for var in (self.source_mode,self.song,self.vocal,self.music): var.trace_add('write',self.source_changed)
    def apply_runtime_mode(self, mode, initial=False):
        self.fields['device'].set('auto')
        if mode == 'stems':
            self.source_mode.set('stems')
            self.fields['backend'].set('yin')
            self.fields['word_timing'].set('acoustic')
        else:
            self.fields['backend'].set('auto')
            self.fields['word_timing'].set('auto')
            if initial or (self.source_mode.get()=='stems' and not (self.vocal.get() or self.music.get())): self.source_mode.set('song')
        self.status.set('AI runtime: ' + {'stems':'existing stems only','cpu':'CPU','cuda':'NVIDIA CUDA (private)','system':'verified system CUDA','external':'existing GPU AI environment'}[mode])

    def initial_runtime(self):
        if not runtime.managed(): return
        mode=runtime.preference()
        if mode is None or (mode != 'stems' and not runtime.installed(mode)):
            self.runtime_dialog(initial=True)
        else:
            self.apply_runtime_mode(mode,initial=True)

    def runtime_dialog(self, initial=False):
        if self.busy: return
        dialog=tk.Toplevel(self.root); dialog.title('OIIA Studio • AI Runtime')
        dialog.transient(self.root); dialog.resizable(False,False)
        frame=ttk.Frame(dialog,padding=18); frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='Choose your processing runtime',font=('TkDefaultFont',16,'bold')).pack(anchor='w')
        ttk.Label(frame,text=runtime.hardware(),wraplength=560).pack(anchor='w',pady=(4,8))
        ttk.Label(frame,text='Optional local AI packages are stored in your user profile, outside Program Files. No downloads happen without your approval.',wraplength=560).pack(anchor='w')
        from .system_cuda import toolkit_candidates, toolkit_status
        candidates=toolkit_candidates()
        ttk.Label(frame,text=toolkit_status(candidates[0] if candidates else None) if candidates else 'System CUDA Toolkit not detected (not required for managed GPU mode).',wraplength=560).pack(anchor='w',pady=(8,0))
        ttk.Label(frame,text='Python is included with OIIA Studio. System CUDA alone cannot run the AI models; standard GPU Torch packages include compatible CUDA libraries. Your installed Toolkit and driver will not be changed.',wraplength=560).pack(anchor='w',pady=(4,6))
        options=[
            ('cuda','NVIDIA GPU acceleration','Managed AI uses CUDA 12.8 libraries independently of your system Toolkit. Missing AI packages may total several GB; allow 12 GiB free.'),
            ('cpu','CPU AI','Uses bundled Python and CPU packages. Allow 5 GiB free. Full-song separation is slower.'),
            ('stems','Existing stems only','No AI download. CPU YIN pitch, acoustic timing and FLAC/MIDI export work immediately.')]
        # Only previously verified external environments are offered. Never ask for
        # a Python path or execute an arbitrary discovered interpreter.
        for mode,label in (('system','Previously verified system CUDA AI'),('external','Previously verified external GPU AI')):
            if runtime.installed(mode): options.append((mode,label,'Reverify the saved environment without package downloads.'))
        available={mode for mode,_,_ in options}
        prior=runtime.preference()
        selected=tk.StringVar(value=prior if prior in available else ('cuda' if runtime.installed('cuda') or runtime.recovery_candidates('cuda') else 'cpu' if runtime.installed('cpu') or runtime.recovery_candidates('cpu') else 'stems'))
        for mode,label,details in options:
            text=label if mode=='stems' else label+' • '+runtime.describe(mode)
            ttk.Radiobutton(frame,text=text,variable=selected,value=mode).pack(anchor='w',pady=(6,0))
            ttk.Label(frame,text=details,wraplength=540).pack(anchor='w',padx=(22,0))
        ttk.Label(frame,text='Model weights download separately on first use. Cached AI packages are reused. Repair creates a new copy, leaving the previous one intact.',wraplength=560).pack(anchor='w',pady=12)
        def choose(repair=False):
            mode=selected.get()
            if mode=='stems':
                try: runtime.select(mode)
                except Exception as exc: messagebox.showerror('AI Runtime',str(exc),parent=dialog); return
                dialog.destroy(); self.apply_runtime_mode(mode,initial); return
            existing=runtime.installed(mode)
            recovering=mode in runtime.MODES and not repair and not existing and bool(runtime.recovery_candidates(mode))
            if mode in runtime.EXTERNAL:
                if not existing:
                    messagebox.showerror('AI Runtime','Saved external environment is no longer available. Select managed GPU or CPU AI instead.',parent=dialog); return
                action='Reverify saved AI runtime? No package downloads.'
            elif existing and not repair:
                action='Verify cached AI runtime? No package downloads.'
            elif recovering:
                action='Existing AI packages found. Verify and activate them? No package downloads. If verification fails, repair is a separate choice.'
            else:
                action=('Install GPU AI using bundled Python? Missing packages can total several GB (allow 12 GiB free).' if mode=='cuda' else 'Install CPU AI using bundled Python? Allow 5 GiB free.')+' Cached packages will be reused. Your system CUDA and driver will not be changed.'
            if not messagebox.askyesno('AI Runtime',action,parent=dialog): return
            dialog.destroy(); self.runtime_cancel=threading.Event()
            self.cancel_runtime_button.pack(side='right',padx=4); self.cancel_runtime_button.configure(state='normal')
            cancel=self.runtime_cancel
            def run(progress):
                if mode in runtime.EXTERNAL: runtime.reverify_saved(mode,progress,cancel)
                elif recovering: runtime.recover(mode,progress,cancel)
                elif existing and not repair: runtime.verify_cached(mode,progress,cancel)
                else: runtime.install(mode,progress,cancel,repair=repair)
                return (mode,initial)
            self.work(run,kind='runtime_ready')
        buttons=ttk.Frame(frame); buttons.pack(fill='x')
        ttk.Button(buttons,text='Continue',command=choose).pack(side='left')
        ttk.Button(buttons,text='Repair / reverify selected',command=lambda:choose(True)).pack(side='left',padx=6)
        ttk.Button(buttons,text='Open runtime folder',command=lambda: self.open_runtime_folder()).pack(side='left')
        def dismiss():
            dialog.destroy()
            if initial:
                self.source_mode.set('stems'); self.fields['backend'].set('yin'); self.fields['word_timing'].set('acoustic')
                self.status.set('AI setup skipped. Open AI Runtime later, or use aligned stems.')
        ttk.Button(buttons,text='Not now',command=dismiss).pack(side='right')
        dialog.protocol('WM_DELETE_WINDOW',dismiss); dialog.grab_set()

    def open_runtime_folder(self):
        try:
            folder=runtime.root(); folder.mkdir(parents=True,exist_ok=True)
            os.startfile(str(folder))
        except OSError as exc: messagebox.showerror('AI Runtime',str(exc),parent=self.root)

    def cancel_runtime(self):
        if self.runtime_cancel is not None:
            self.runtime_cancel.set(); self.cancel_runtime_button.configure(state='disabled')
            self.status.set('Cancelling AI runtime installation…')

    def finish_runtime(self):
        self.runtime_cancel=None; self.cancel_runtime_button.pack_forget()

    def about(self):
        from .words import available
        messagebox.showinfo('About OIIA Studio',f'OIIA Studio {VERSION}\nLocal cat vocal reconstruction\nOO/OH, EE (i.wav), IH (i2.wav), AA\nWord timing: '+('Whisper installed' if available() else 'optional Whisper not installed'),parent=self.root)

    def draw_progress(self):
        c=self.progress_canvas; c.delete('all'); w=max(1,c.winfo_width()); h=max(1,c.winfo_height())
        if self.progress_percent is None:
            self.progress_tick=(self.progress_tick+1)%30
            x=(w+w*.25)*self.progress_tick/30-w*.25
            c.create_rectangle(x,0,x+w*.25,h,fill='#1976d2',outline='')
            label=self.stage_text.get()
        else:
            c.create_rectangle(0,0,w*self.progress_percent/100,h,fill='#1976d2',outline='')
            label=f'{self.stage_text.get()} • {self.progress_percent:.0f}%'
        c.create_text(w/2,h/2,text=label,fill='white',font=self.progress_font)

    def append_log(self,line):
        box=self.log_text; box.configure(state='normal'); box.insert('end',str(line)+'\n')
        total=int(box.index('end-1c').split('.')[0]);
        if total>3001: box.delete('1.0',f'{total-3000}.0')
        box.see('end'); box.configure(state='disabled')

    def save_log(self):
        if not self.log_path.is_file():
            messagebox.showinfo('Log','No processing log yet.'); return
        out=filedialog.asksaveasfilename(initialfile=self.log_path.name,defaultextension='.log',filetypes=[('Log file','*.log'),('Text','*.txt')])
        if out:
            try:
                if Path(out).suffix.lower() not in ('.log','.txt'): raise ValueError('Choose a .log or .txt file.')
                self.safe_output(out)
                if Path(out).resolve()!=self.log_path.resolve(): shutil.copyfile(self.log_path,out)
                self.status.set(f'Saved log: {out}')
            except (OSError,ValueError) as exc: messagebox.showerror('Save log',str(exc))

    def install_update(self):
        if self.busy:return
        from .updater import validate_update, launch_update
        path=filedialog.askopenfilename(filetypes=[('OIIA Studio MSI','*.msi')])
        if not path:return
        try:
            version=validate_update(path)
            if messagebox.askyesno('Install update',f'Install OIIA Studio {version}? The application will close. Use only a trusted installer, with its accompanying CAB files.'):
                self.stop(); launch_update(path); self.close()
        except Exception as exc: messagebox.showerror('Update',str(exc))

    def choose_cat(self):
        if self.busy: return
        path=filedialog.askopenfilename(filetypes=[('Animated GIF / PNG / WebP','*.gif *.png *.apng *.webp'),('All files','*')])
        if not path: return
        try:
            count=source_count(path)
            selection=simpledialog.askstring('Select one spin',f'{count} original frames. Enter inclusive start:end for one continuous rotation; use all frames if it already loops.',initialvalue=f'0:{count-1}',parent=self.root)
            if selection is None: return
            start,end=map(int,selection.split(':'))
            loaded=self.cat.import_loop(path,start,end)
            self.status.set(f'Loaded {loaded} actual cat frames. Animation saved for next launch.')
        except Exception as exc:
            messagebox.showerror('Cat animation',str(exc),parent=self.root)

    def choose(self,var):
        p=filedialog.askopenfilename(filetypes=[('Audio','*.wav *.flac *.mp3 *.m4a *.ogg *.aac *.aiff *.opus'),('All files','*')]);
        if p: var.set(p)
    def settings(self):
        s=Settings(follow=self.follow.get(),**{k:(v.get() if k in ('bank','mode','backend','device','style','gate_mode','word_timing') else int(v.get()) if k in ('transpose','min_ms','workers') else float(v.get())) for k,v in self.fields.items()}); s.validate(); return s
    def source_changed(self,*_):
        self.set_buttons()
        if not self.busy and self.project is not None and self.input_paths()!=self.loaded_paths:
            self.status.set('Source changed. Analyze & render the selected audio before exporting.')

    def set_buttons(self):
        same_source=self.project is not None and self.input_paths()==self.loaded_paths
        for i,b in enumerate(self.buttons):
            b.configure(state='disabled' if self.busy or (i>0 and not same_source) else 'normal')
        for radio in self.source_radios:
            radio.configure(state='disabled' if self.busy else 'normal')
        for mode,entry,browse in self.source_widgets:
            state='normal' if not self.busy and self.source_mode.get()==mode else 'disabled'
            entry.configure(state=state); browse.configure(state=state)
        for widget,normal in self.setting_widgets:
            widget.configure(state='disabled' if self.busy else normal)

    def work(self,fn,kind='done'):
        if self.busy:return
        self.stop(); self.busy=True; self.set_buttons(); self.cat.start(); self.status.set('Processing…')
        self.tabs.select(self.logs_tab); self.progress_state=ProgressState(); self.stage_text.set('Preparing'); self.progress_percent=None; self.draw_progress()
        def task():
            try:
                with self.log_path.open('a',encoding='utf-8') as log:
                    def progress(s):
                        log.write(str(s)+'\n'); log.flush(); self.jobs.put(('status',str(s))); print(s,flush=True)
                    result=fn(progress)
                    progress('Worker completed successfully.')
                self.jobs.put((kind,result))
            except Exception as e:
                detail=traceback.format_exc()
                try:
                    with self.log_path.open('a',encoding='utf-8') as log: log.write(detail)
                except OSError: pass
                print(detail,flush=True)
                self.jobs.put(('trace',detail)); self.jobs.put(('error',str(e)))
        try:
            threading.Thread(target=task,daemon=True).start()
        except Exception:
            self.busy=False; self.cat.stop(); self.set_buttons(); raise

    def analyze(self):
        if self.busy:return
        try:
            settings=self.settings(); paths=self.input_paths(); mode=self.source_mode.get()
            if not all(paths):raise ValueError('Select the required audio files first.')
            if runtime.managed() and (mode=='song' or settings.backend=='crepe' or settings.word_timing=='words') and not runtime.resolve(settings.device,required=False)[0]:
                messagebox.showinfo('AI Runtime required','This operation needs a verified AI runtime. Choose NVIDIA GPU or CPU AI. Python is already bundled; no Python selection is needed.',parent=self.root)
                self.runtime_dialog(); return
            # Invalidate previous audio before a new analysis. A failed job cannot export a stale mix.
            self.stop(); self.project=None; self.loaded_paths=None; self.pending_paths=paths; self.dirty=False
            self.duration=0; self.seek.configure(to=1); self.table.delete(*self.table.get_children())
            self.rendered_source.set('Rendered source: none (analyzing selected input)')
            def run(progress):
                for path in paths:
                    if not Path(path).is_file():raise ValueError(f'Audio file not found: {path}')
                progress(f'Selected source ({mode}): ' + ' | '.join(paths))
                return build_song(paths[0],settings,progress) if mode=='song' else build(paths[0],paths[1],settings,progress)
            self.work(run)
        except Exception as e:messagebox.showerror('Analysis',str(e))
    def rerender(self):
        if self.busy or self.project is None:return
        try:
            s=self.settings(); p=self.project
            if self.input_paths()!=self.loaded_paths:raise ValueError('Input paths changed. Use Analyze & render.')
            if any(getattr(s,k)!=getattr(p.settings,k) for k in ('bank','gate_db','min_ms','vowel_split','mode','backend','device','style','gate_mode','word_timing')):raise ValueError('Analysis settings changed. Use Analyze & render to recalculate the transcription.')
            def run(progress):
                new=replace(p,settings=s); new.render(progress); return new
            self.work(run)
        except Exception as e:messagebox.showerror('Render',str(e))
    def poll(self):
        try:
            # Bound each polling pass so model progress cannot starve the animation.
            for _ in range(100):
                try:kind,val=self.jobs.get_nowait()
                except queue.Empty:break
                if kind=='status':
                    shown=display_rate(val)
                    self.append_log(shown)
                    stage,percent=self.progress_state.feed(val); self.stage_text.set(stage); self.progress_percent=percent; self.status.set(shown[-220:])
                elif kind=='trace': self.append_log(val)
                elif kind=='error':
                    if self.runtime_cancel is not None: self.finish_runtime()
                    self.cat.stop(); self.busy=False; self.pending_paths=self.loaded_paths; self.set_buttons()
                    self.stage_text.set('Failed'); self.progress_percent=0; self.draw_progress(); self.status.set('Processing failed.'); messagebox.showerror('Processing error',val+'\n\nLog: '+str(self.log_path))
                elif kind=='runtime_ready':
                    self.finish_runtime(); self.cat.stop(); self.busy=False; self.set_buttons()
                    self.apply_runtime_mode(*val); self.stage_text.set('AI runtime ready'); self.progress_percent=100
                elif kind=='exported':
                    self.cat.stop(); self.busy=False; self.set_buttons(); self.stage_text.set('Export complete'); self.progress_percent=100; self.status.set(val); print(val,flush=True)
                elif kind=='done':
                    self.cat.stop(); self.project=val; self.loaded_paths=self.pending_paths; self.busy=False; self.dirty=False
                    self.duration=len(val.mix)/E.SR; self.seek.configure(to=self.duration); self.position.set(0); self.populate()
                    self.rendered_source.set('Rendered source: ' + ' | '.join(self.loaded_paths))
                    self.set_buttons()
                    msg=f'Render complete: {len(val.events)} syllables • {self.duration:.2f}s. Ready to play or export.'
                    self.stage_text.set('Render complete'); self.progress_percent=100; self.status.set(msg); print(msg,flush=True)
            if self.proc is not None:
                if self.proc.poll() is not None:
                    err=self.proc.stderr.read().decode(errors='replace').strip() if self.proc.stderr else ''
                    if self.proc.stderr:self.proc.stderr.close()
                    if self.proc.returncode or err:self.status.set('Playback ended: '+(err or str(self.proc.returncode)))
                    self.proc=None; self.position.set(0)
                elif not self.drag:self.position.set(min(self.duration,self.start_at+time.monotonic()-self.started))
            def fmt(v):return f'{int(v)//60}:{int(v)%60:02}'
            self.clock.set(f'{fmt(self.position.get())} / {fmt(self.duration)}')
        except Exception:
            # Report callback failures rather than silently losing the poll timer.
            detail=traceback.format_exc(); traceback.print_exc()
            self.append_log(detail)
            with self.log_path.open('a',encoding='utf-8') as log: log.write(detail)
            self.status.set('GUI update failed; see live log.')
        finally:
            self.draw_progress(); self.poll_timer=self.root.after(100,self.poll)
    def populate(self):
        self.table.delete(*self.table.get_children())
        for i,e in enumerate(self.project.events):self.table.insert('','end',iid=str(i),values=(f'{e.start:.3f}',f'{e.end:.3f}',e.note,f'{e.sample} • {E.SAMPLE_LABELS[e.sample]}',f'{e.score:.2f}'))
    def current(self):
        s=self.table.selection(); return int(s[0]) if s else None
    def selected(self,_=None):
        i=self.current()
        if i is not None and self.project:
            e=self.project.events[i]; self.edit_sample.set(e.sample); self.edit_note.set(str(e.note))
    def apply(self):
        i=self.current()
        if i is None or self.busy:return
        try:
            n=int(self.edit_note.get()); e=self.project.events[i]
            if not 24<=n<=96:raise ValueError('Choose a MIDI note 24–96.')
            e.pitch=[p+n-e.note for p in e.pitch]; e.note=n; e.sample=self.edit_sample.get(); self.populate(); self.table.selection_set(str(i)); self.dirty=True; self.status.set('Edits pending. Re-render before playing or exporting.')
        except ValueError as e:messagebox.showerror('Edit',str(e))
    def delete(self):
        i=self.current()
        if i is not None and not self.busy:self.project.events.pop(i); self.populate(); self.dirty=True; self.status.set('Edits pending. Re-render before playing or exporting.')
    def jump(self):
        i=self.current()
        if i is not None and not self.busy:self.pause(); self.position.set(max(0,self.project.events[i].start+self.project.settings.offset))
    def input_paths(self):
        paths=[self.song.get()] if self.source_mode.get()=='song' else [self.vocal.get(),self.music.get()]
        return tuple(os.path.abspath(p.strip()) if p.strip() else '' for p in paths)
    def ready(self):
        if self.busy or not self.project:return False
        try:
            if self.input_paths()!=self.loaded_paths:raise ValueError('Input paths changed. Use Analyze & render.')
            if self.dirty or self.settings()!=self.project.settings:raise ValueError('Re-render pending edits/settings before playback or export.')
        except Exception as e:messagebox.showerror('Not ready',str(e)); return False
        return True
    def play(self):
        if not self.ready():return
        self.pause(); p=self.project
        try:
            mode=self.mode.get(); data={'Mix':p.mix,'Cat solo':p.cat,'Instrumental':p.backing,'Original vocal':p.vocal}[mode]
            if mode=='Original vocal':
                aligned=np.zeros(len(p.mix),np.float32); shift=round(p.settings.offset*E.SR); a=max(0,shift); b=min(len(aligned),shift+len(data))
                if b>a:aligned[a:b]=data[a-shift:b-shift]
                data=aligned
            elif mode=='Instrumental' and len(data)<len(p.mix):data=np.pad(data,((0,len(p.mix)-len(data)),(0,0)))
            E.save_audio(self.preview,data); pos=self.position.get(); pos=pos if pos<len(data)/E.SR else 0; self.position.set(pos)
            self.proc=subprocess.Popen([E.require_binary('ffplay'),'-nodisp','-autoexit','-loglevel','error','-ss',str(pos),str(self.preview)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,**E.child_process_options()); self.start_at=pos; self.started=time.monotonic()
        except Exception as e:messagebox.showerror('Playback',str(e))
    def pause(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.position.set(min(self.duration,self.start_at+time.monotonic()-self.started)); self.proc.terminate()
                try:self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:self.proc.kill(); self.proc.wait()
            if self.proc.stderr:self.proc.stderr.close()
            self.proc=None
    def stop(self):self.pause(); self.position.set(0)
    def seek_start(self,_):self.drag=True; self.was_playing=self.proc is not None; self.pause()
    def seek_end(self,_):self.drag=False; self.play() if self.was_playing else None
    def safe_output(self,*paths):
        inputs={Path(p).resolve() for p in (self.song.get(),self.vocal.get(),self.music.get(),*(self.loaded_paths or ())) if p.strip()}
        if any(Path(p).resolve() in inputs for p in paths):raise ValueError('Do not overwrite the original stems.')
    def export_name(self,suffix):
        if not self.loaded_paths:return 'oiia'+suffix
        return Path(self.loaded_paths[0]).stem+suffix

    def export(self):
        if not self.ready():return
        out=filedialog.asksaveasfilename(initialfile=self.export_name('-OIIA.flac'),defaultextension='.flac',filetypes=[('FLAC','*.flac'),('WAV','*.wav')])
        if not out:return
        try:
            midi=Path(out).with_suffix('.mid'); self.safe_output(out,midi)
            if Path(out).suffix.lower() not in ('.flac','.wav'):raise ValueError('Choose FLAC or WAV.')
            if midi.exists() and not messagebox.askyesno('Overwrite MIDI?',f'Replace {midi}?'):return
            project=self.project
            def run(progress):
                progress(f'Encoding mix and MIDI: {out}'); project.export(out,midi)
                return f'Exported {out} and {midi}'
            self.work(run,kind='exported')
        except Exception as e:messagebox.showerror('Export',str(e))

    def export_cat(self):
        if not self.ready():return
        out=filedialog.asksaveasfilename(initialfile=self.export_name('-cat.flac'),defaultextension='.flac',filetypes=[('FLAC','*.flac'),('WAV','*.wav')])
        if out:
            try:
                self.safe_output(out); project=self.project
                def run(progress):
                    progress(f'Encoding cat stem: {out}'); project.export(None,cat_path=out)
                    return f'Exported {out}'
                self.work(run,kind='exported')
            except Exception as e:messagebox.showerror('Export',str(e))
    def export_backing(self):
        if not self.ready():return
        out=filedialog.asksaveasfilename(initialfile=self.export_name('-instrumental.flac'),defaultextension='.flac',filetypes=[('FLAC','*.flac'),('WAV','*.wav')])
        if out:
            try:
                self.safe_output(out); project=self.project
                def run(progress):
                    progress(f'Encoding unprocessed backing: {out}'); project.export(None,backing_path=out)
                    return f'Exported backing {out}'
                self.work(run,kind='exported')
            except Exception as e:messagebox.showerror('Export backing',str(e))

    def close(self):
        if self.busy:
            messagebox.showinfo('Processing','A job is running. Close after it finishes to avoid interrupting the model or cache write.'); return
        self.stop(); self.root.after_cancel(self.poll_timer); self.tmp.cleanup(); self.root.destroy()

def launch():
    set_app_id()
    root=tk.Tk(); studio=Studio(root); root.after(150,studio.initial_runtime); root.mainloop()
