# OIIA Studio 2.8.9

<p align="center">
  <img src="assets/readme/wordmark.png" alt="OIIA Studio logo with the lime-green cat" width="420">
</p>

![OIIA Studio promotional showcase](assets/readme/banner.webp)

Native desktop audio replacement workstation. Includes the cleaned O/EE/IH/AA samples, actual spinning cat animation, adaptive gate, word-aware rap mode, live logs, progress and FLAC/WAV/MIDI export. **New: optional, separately installed AI runtimes.** This is source and a Windows build kit, not a compiled EXE or MSI.

## Application screenshot

The actual OIIA Studio 2.8.7 window, supplied by the developer, preserved without cropping or retouching. The banner above is promotional artwork.

![Actual OIIA Studio desktop window](assets/readme/screenshot.webp)

## Windows: update or build

1. Close Studio. Extract this ZIP's **contents** into the existing source directory, overwriting files. Keep `.venv` and your audio projects.
2. For source launch: run `setup-windows.bat` (core dependencies only), then `launch-windows.bat`. No CUDA question or installation in the default setup. On an existing working core environment, launch directly.
3. For the standalone app: rename an old `dist\OIIA Studio` if present; run `build-windows-exe.bat`. It creates a **separate `.venv-core`** and packages only core Python, NumPy/SciPy, SoundFile, Mido, Pillow, Tk, FFmpeg/FFplay, assets, and app code. It refuses a core environment containing Torch/ONNX/Whisper. Open `dist\OIIA Studio\OIIA-Studio.exe` after the smoke test succeeds.
4. For MSI installation: follow [INSTALL-MSI.md](INSTALL-MSI.md). No AI runtime is bundled in the MSI.

Build prerequisites: Windows x64, Python 3.11 x64 with Tcl/Tk and launcher (`winget install -e --id Python.Python.3.11`), full FFmpeg including ffplay (`winget install -e --id Gyan.FFmpeg`), .NET Framework 4.8 compiler for the launcher, and .NET 8 SDK plus WiX 5 for MSI. Reopen your terminal after installing tools. The finished EXE does not require a separately installed Python or FFmpeg. Keep the portable folder together.

## First launch / AI Runtime button

Choose one option. **No AI packages are downloaded without the user approving installation.**

- **NVIDIA GPU (managed AI, CUDA 12.8):** several GB of downloads, allow at least 12 GiB free for install and caching. Uses the pinned PyTorch 2.11.0 + CUDA 12.8 wheel trio and ONNX Runtime GPU 1.22.0. Requires compatible NVIDIA driver, not a separately installed CUDA Toolkit. Does not replace system CUDA.
- **CPU AI:** smaller downloads, allow 5 GiB free. CPU RoFormer separation, CREPE and Whisper; may be slow. Auto pitch uses YIN on CPU unless CREPE explicitly selected.
- **Existing stems only:** no AI packages. Select already aligned vocal and instrumental tracks; YIN and acoustic timing work entirely locally.

Python is already bundled. No Python or Toolkit path picker is shown. The dialog reports GPU/driver and system Toolkit detection separately from AI readiness. Previously verified system/external environments are offered only when their saved interpreter still exists and passes basic path checks; they can be reverified without downloading. A new system-only configuration is not offered because this release does not supply system-linked AI binaries. Broken old venv launchers are rejected. Continue with an installed option to verify its native runtime without downloading; Repair / reverify rechecks an existing external environment without changing it; private runtime repair creates a fresh candidate. The first runtime setup uses the live log tab and a progress bar for individual downloads (bytes and measured transfer rate, not a fake whole-install ETA). Cancel stops installation and leaves existing verified runtime untouched. Setup verifies package versions, imports, Torch tensor operation, ONNX inference and a synthetic CREPE pitch test. Full RoFormer and Whisper model inference are not part of this installation check. Models download separately during first use; song audio is processed locally.

All neural inference runs in separate Python subprocesses on Windows. A compatible runtime is reused across app updates; the compatibility fingerprint changes only when requirements/ABI change. Startup checks the cached interpreter and verified manifest; selecting a cached runtime runs the actual verification again. If incompatible or absent, setup is offered, not forced. There is no automatic package upgrade or online MSI release feed. Runtime selection is stored per Windows user. `auto` uses the selected runtime; explicit CPU/CUDA requires the corresponding verified runtime, unless using YIN. Stem-only mode disables neural features. The GUI asks for a verified AI runtime before full-song processing or explicit CREPE/Whisper use. Aligned stems with YIN/acoustic timing require no AI. The separation cache is preserved.

## User data

All writable AI data lives outside Program Files under `%LOCALAPPDATA%\OIIAStudio`:

- `runtime\versions`: independent CPU and GPU interpreters/packages; `cpu.json` and `cuda.json` point to active private versions; `system.json` and `external.json` retain previously verified legacy Python/Toolkit paths; `settings.json` records selection.
- `downloads`: app pip cache when populated; otherwise the existing `%LOCALAPPDATA%\pip\Cache` is reused in place when available. Missing packages may still download.
- `models`: RoFormer/Whisper weights; `stems`: cached separation results; `logs`: processing/session logs; `numba`: compilation cache.

After closing all Studio instances, you can remove the downloads cache or old version directories not referenced by `cpu.json` or `cuda.json`. Do not delete an active runtime while any job is running. Previous runtimes are retained to avoid destroying working installations on failure, so disk use can grow. A source-mode runtime uses a venv tied to its original system Python; if that Python is removed, repair from the installed app to create an independent runtime. MSI uninstall/upgrade does not remove user data.

## Use the app

Full song: select input, choose `auto` for device, and Analyze & render. Or choose Aligned stems for your own acapella and backing. Default Auto gate uses separate onset/hold thresholds and compares aligned backing against vocals for bleed. Select Strict for tougher artifact rejection; Manual retains the previous fixed threshold. Rap/Hybrid preserve pitch slides and use word timing when available. `i.wav` is EE (bee); `i2.wav` is IH (kit). Choose Varied, Cycle or Acoustic sample assignment. Export mixed FLAC/WAV plus MIDI, dry cat stem or backing. The MIDI contains performance data, not samples. Use the Live processing log tab to save diagnostic logs. About shows the version. The separation, synthesis and mixing algorithms are unchanged; vocal event gating and octave-low pitch correction are updated. Verification imports Whisper and the separator but does not download or run their full model weights. Previously verified external Python paths are trusted legacy selections, not sandboxed. New installations use bundled Python.

CLI from source on Windows:

```powershell
.\.venv\Scripts\python.exe -m oiia runtime status
.\.venv\Scripts\python.exe -m oiia runtime install cuda
.\.venv\Scripts\python.exe -m oiia runtime install cpu
.\.venv\Scripts\python.exe -m oiia runtime select stems
.\.venv\Scripts\python.exe -m oiia render --song "song.flac" --device auto --output "remix.flac"
.\.venv\Scripts\python.exe -m oiia render --vocals "vocals.flac" --instrumental "instrumental.flac" --device cpu --backend yin --word-timing acoustic --output "remix.flac"
```

`runtime install` is explicit consent to download. `runtime repair cuda` forces a new candidate; `setup-windows.bat /cuda` remains an explicit CLI convenience, not needed for the MSI. `install-word-timing.bat` now directs users to AI Runtime because Whisper is included in both AI modes.

Linux: `python -m pip install -r requirements.txt`, install FFmpeg/Tk, run `python -m oiia`. Managed runtime installer and MSI are Windows-only. Linux optional AI still uses local installed packages and existing source adapter; it is not part of the managed installer contract.

## Verification and limits

See [RELEASE-CHECKS.md](RELEASE-CHECKS.md). Windows install/download/inference and MSI upgrade require testing on a real Windows machine. Package versions for direct AI dependencies are pinned, but this is not a complete hash-locked transitive dependency distribution. Package integrity uses normal HTTPS/index/pip checks; no separate signed runtime manifest, publisher signature or online updater exists. Actual songs may still have separation, pitch, gate or transcription artifacts. Verify third-party software/sample redistribution rights before publishing.

### CUDA Toolkit versus AI runtime
The dialog reports the installed Toolkit independently of AI readiness. CUDA 13.5 can coexist with the managed CUDA 12.8 Torch runtime. No system-linked Torch/ONNX distribution is supplied, so detecting a Toolkit alone does not enable GPU processing. If a previously verified system-linked environment is available, it can be reverified without downloads; otherwise use managed GPU AI. Neither the driver nor system Toolkit is changed. For MSI recovery use the generated `install-with-log.ps1`; preserve `%LOCALAPPDATA%\OIIAStudio`.

### 2.8.5 runtime detection
System CUDA Toolkit detection is independent from managed AI setup. The GPU choice now describes AI package status, not system CUDA status. If a runtime registration is missing, the app scans its own `runtime/versions` folders for verified stamps or matching package metadata. Continue verifies and registers recovered packages without running pip; failure does not trigger a download. Repair is a separate opt-in operation. The private AI backend remains CUDA 12.8, not system-only CUDA 13.5.

### 2.8.6 phrase gate

Start with **Strict**, gate -22 dB relative, for noisy separated stems. Auto is more forgiving with quiet vocals. Closer to zero increases the relative opening threshold. Both adaptive modes use a short confidence-persistence requirement to start weak phrases and a lower hold threshold to preserve existing words. A strong phrase may bridge a pitch confidence dropout of up to 90 ms, only when bounded by voiced anchors and with adequate energy and no backing-correlated rejection. The gate compares aligned stereo backing with vocal audio; this is a heuristic, not a trained voice activity detector. Uncorrelated or strongly voice-like artifacts may remain; real quiet vocals mixed with similar pitched backing can be rejected. The gate does not change the backing. Re-run Analyze & render (not Re-render edits / mix). Cached separated stems and AI runtime remain compatible.

### 2.8.7 layout and pitch

Startup targets a 1080×1020 client area, capped to the display; the footer is reserved before the expanding notebook. Upper controls scroll vertically when necessary to preserve the notes/log pane. The blue bar and live log display iteration throughput as `oiias per second` (not actual syllables per second); saved logs retain native worker output. Both CREPE and YIN now check accepted voiced frames for octave-low estimates using waveform periodicity at half and quarter periods. Corrections require sustained evidence; real bass notes and glides are not globally octave-shifted. Re-analyze existing songs to apply pitch repair. No AI runtime or cache changes.

### 2.8.8 branding

The supplied logo and promotional banner are tracked under `assets/readme/`; the original logo is retained as `logo.webp`. The program icon uses the separately approved full-square OIIA cat on lime green, resized without cropping into `assets/icon/oiia-studio.png` and a multi-resolution Windows `.ico` (updated in 2.8.9). The launcher embeds the ICO, Tk uses the PNG at multiple sizes, and the direct MSI Start menu shortcut and Apps & Features icon reference the branded launcher. Windows taskbar grouping uses a stable AppUserModelID shared by the GUI and shortcut. Existing pins may need to be unpinned and pinned again to refresh Windows icon caches. Audio algorithms, AI runtime compatibility and user data are unchanged.
