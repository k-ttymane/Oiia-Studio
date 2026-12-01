# 2.8.6 adaptive phrase-gate audit

- Auto/Strict now require persistent low-uncertainty onset evidence, use a lower sustain threshold, and reject quiet vocal frames strongly correlated with the aligned instrumental (left, right, mid, side). Strict raises onset evidence and backing rejection; Manual retains fixed-threshold gating.
- Strong phrases bridge bounded pitch dropouts up to 90 ms only when energy remains adequate; backing-rejected frames cannot be interpolated into audible syllables. Word-owned long gaps retain silent envelopes.
- Synthetic regression with actual cat samples over continuous 6% backing leakage: 346 frames rejected in Auto and 348 in Strict; all three phrases retained and cat audio exactly zero in sampled pauses. YIN detected the weakest high note an octave low in this fixture (pitch class correct); this is not a pitch tracking fix. Added tests cover short ghost hits versus fast strong words, strong 80 ms dropouts versus silence, and antiphase/short backing.
- No runtime, model, or separator cache ABI changes. No Windows/MSI or actual song/GPU tests performed. Backing correlation is heuristic; false rejection or uncorrelated leakage remains possible.

# 2.8.1 release audit

- Added opt-in system CUDA and external GPU environment reuse. Neither path invokes pip or downloads AI packages. User chooses trusted existing Python; toolkit-only systems still require compatible AI engines.
- System mode checks `nvcc --version`, loads the selected toolkit runtime DLL, calls `cudaRuntimeGetVersion`, checks Torch CUDA major/minor compatibility, exercises Torch CUDA matrix/convolution, ONNX CUDA MatMul without CPU fallback and CREPE, and verifies loaded CUDA library paths. cuDNN may reside separately and is logged. This is conservative: stock wheels loading bundled CUDA DLLs are rejected by strict system mode. Existing GPU reuse is available separately.
- Prior runtime choice preserved on verification failure or cancellation. Existing GPU paths are referenced, not copied or modified. Model weights may download separately at first use. No source separation/Whisper model inference was performed in these tests.
- Observed: 41 tests passed on Linux with a virtual Tk display. Tests include mocked external verification routing, GUI confirmation, missing toolkit, incompatible versions, DLL provenance rules, cancellation and previous-runtime preservation, and the original 35 tests. Windows native DLL enumeration, CUDA inference, and EXE/MSI compilation remain unverified. No claim that any particular CUDA 13.5 installation or existing Python environment is compatible.
- App version incremented; private runtime ABI unchanged, so compatible cached 2.8.0 CPU/CUDA runtimes remain reusable.

---

Previous release audit follows.

# Release verification: 2.0 preview

**Verdict: insufficient evidence for a production release.** CPU aligned-stem path is observed working; CUDA/full-song inference is implemented against documented APIs but not run here. This is a source preview, not a production-quality claim. Target: supplied v0.1 source upgraded in a separate directory; no Git revision or CI supplied. Windows x64/Python 3.11 intended; observed Linux/Python 3.13.5. No numerical speedup claimed.

| ID | Severity | Pass | Location | Evidence / disposition |
|---|---|---|---|---|
| F-001 | P1 | 2, 9 | separation.py worker; neural.py track | Unverified: actual model download/inference, dependency resolution and CUDA on target Windows machine. No fake success; worker failure propagates. Run setup and full-song smoke on target. |
| F-002 | P1 | 2, 3 | engine.py analyze | Observed: basic synthetic pitch and repeated articulation work, but some sustained synthetic vowels split extra times; human rap/singing and overlapping voices unverified. Needs annotated real-vocal fixtures and listening tests. |
| F-003 | P2 | 3, 5 | gui.py close; separation.py separate_song | Source-verified: UI rejects closure during a job, but no cancel or model timeout. Long inference can block further jobs. |
| F-004 | P2 | 8 | separation.py cache_root; engine.py decode | Source-verified: unbounded on-disk stem cache, whole-track decoding. Costs grow with inputs; no benchmark. LPC matching now uses bounded blocks instead of an all-frame broadcast. |
| F-005 | P2 | 3 | pipeline.py export | Fixed: encoding failures no longer overwrite previously existing output before other requested encodings complete. Observed with invalid cat export. Renames remain atomic only per file. |
| F-006 | P2 | 4, 9 | samples; upstream | Unverified redistribution rights; supplied repos had no clear top-level license. No remote code installation beyond explicitly chosen dependency/model downloads. |
| F-007 | P2 | 2 | engine.py render_event; separation.py worker | Source-verified: rendered cat stem contains only bank audio. Unverified: residual human vocal bleed in separated backing; no guaranteed lyrics-free result. |

## Checks and coverage

Fresh local checks (Linux, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SoundFile 0.13.1, FFmpeg and Xvfb installed):

- `python -m unittest discover -s tests -v`: seven tests passed. Existing tests cover pitch targets, actual FLAC/WAV and MIDI timing, mix arithmetic, sample bank and silence. New tests cover eight rapid synthetic attacks at one pitch, full-song routing with the separator mocked, cache publishing/failure with a simulated child process, and export rollback before publication. Neither mocked check establishes neural model quality.
- `python -m compileall -q oiia tests`: passed.
- `python -m oiia render --vocals demo/synthetic-vocals.flac --instrumental demo/instrumental.flac --device cpu --backend yin --output /tmp/oiia2-test.flac --cat-stem /tmp/oiia2-cat.flac --events /tmp/oiia2-events.json`: passed; generated FLAC/MIDI/JSON, 20 events. Invalid mutually incompatible input invocation rejected.
- Native GUI via Xvfb and SDL dummy audio: actual analysis/render, FFplay process startup and pause, mix gain rerender passed. Physical audio device and Windows untested.

Coverage: mapped CLI/GUI entry points through shared pipeline, separation child process, DSP, audio and MIDI export; inspected inputs, path collisions, error propagation, temporary resources, state transitions, packaging instructions, and cache. No independent vulnerability scan, full dependency lock, target clean AI install, real human test set, Windows execution, or latency/VRAM benchmark. No wheel or installer is claimed: delivery is a source ZIP with batch setup. Upstream files retained for attribution/reference only, not runtime imports.

## Next verification

1. On Windows run setup (CUDA Y), confirm CUDA available, then `python -m oiia render --song <test-song> --device cuda --output <out.flac>` using the venv interpreter. Confirm the console prints `Separation backend: cuda` and `Pitch backend: CREPE full on cuda`, valid output and no residual audible lyrics. Repeat to test cache. Test on an NVIDIA device with sufficient VRAM.
2. Compare rap and singing with hand-annotated onsets and F0, track missed/extra syllables, listen to transitions and quiet notes. Tune segmentation against independently annotated fixtures; avoid declaring a single model best without listening and benchmarks.
3. Add cancellation, bounded cache management, polyphonic processing and optional neural phoneme guidance if evidence warrants. Keep CPU fallback and original aligned-stem interface.

## 2.1 update: processing mascot and CUDA installer repair

- **F-008 (P1, packaging; fixed in source, target validation pending):** The supplied Windows installation log showed that the second pip installation replaced `torch 2.11.0+cu128` with `2.15.0`, leaving the old native Torchaudio library. Both install phases now use `constraints-cuda.txt` and install the matching TorchVision wheel as part of the initial trio. `repair-cuda.bat` can repair an existing venv and checks imports, CUDA availability and an actual CUDA tensor operation. Windows dependency resolution and GPU inference remain untested here.
- **Mascot:** user-supplied `oiia-cat-02.gif` decoded as one static PNG, not an animated GIF. Bundled frames use a green-screen key and a simulated vertical-axis cutout rotation, not original 3D footage. Tk owns one timer; `Studio.work` starts it and `Studio.poll` stops it for both success and failure. No additional runtime package.
- Observed on Linux with Xvfb: `xvfb-run -a python -m unittest discover -s tests -v` passed all eight tests, including a real aligned-stem render and controlled worker failure that exercised animation start, frame advance, idle reset and timer cleanup. `python -m compileall -q oiia tests` passed. Windows batch execution untested.

## 2.2 update: fixed-corner green-screen processing cat

- **Mascot placement/behavior:** the cat widget is now a top-right overlay anchored with `place(..., anchor='ne')` instead of being packed into the header row. It stays visible at idle, preserves the green background in every bundled PNG frame, and spins only while a worker job is active.
- **Loop quality:** the bundled frame set excludes a duplicated terminal frame, so the Tk timer wraps directly from the last rotation frame back to the first without an intentional stop. A GUI smoke test now checks both initial advancement and continued advancement while a job is running.
- **Observed checks here:** `python -m unittest discover -s tests -v` passed (8 tests, 1 skipped due to no display). The GUI test would run under a real display or Xvfb.

## 2.3 repair release

- F-008: existing Torch trio constraints retained; added ORT 1.22.0 constraint to avoid reported CUDA 13 DLL mismatch with Torch cu128. CPU/GPU ORT wheel collision handled in repair. Base requirements installed in repair and setup; launcher no longer falls back to unrelated system Python. `oiia.preflight` tests imports and, in CUDA mode, actual Torch and ONNX tensor operations. Windows native checks are still unrun here.
- F-009: installer previously ran desktop tests with demo audio. Removed from setup (tests remain separately runnable). App contains no demo fallback in production routing. The supplied log identifies Blue Skies as actual input and shows completed separation, CREPE CUDA and 1213 detected events; it ends at event 1201, so the exact cause of the reported freeze or wrong audio is not established.
- F-010: source widgets gated by selected mode, previous project invalidated before new analysis, source paths captured before worker starts, source provenance shown in header, export disabled on source mismatch. Export moved off UI thread. Explicit completion logs and full worker traceback; UI poll timer reschedules even if a callback throws. Cat layout reserves header space.
- Observed Linux/Python 3.13: `python -m oiia.preflight`, `python -m compileall -q oiia tests`, `xvfb-run -a python -m unittest discover -s tests -v`: all nine tests passed, including switching between two distinct backing tracks through GUI full-song/stem paths, checking FLAC samples match the selected project, MIDI existence, failed source clearing old mix, animation lifecycle. The separator in this source-routing test is mocked; rendering and export are real. No Windows batch execution, GPU test, or original user-song audio available here.
- Reference: https://pytorch.org/get-started/previous-versions/ and https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html (CUDA 12.x / cuDNN 9 compatibility).

## 2.4 update

- Missing Torch in the user log is observed in the Windows venv named in that traceback. The previous core-only setup was allowed to omit AI dependencies; full-song uncached separation now checks for Torch and Audio Separator before launching a child and identifies the current interpreter plus repair command. `/cuda` explicitly selects the existing constrained CUDA install flow. No Windows runtime or GPU is available here, so actual installation is not yet verified.
- The supplied file is a static PNG (verified binary signature and Pillow frame count). The mascot imports real GIF/APNG/WebP frames locally and persists the selected range as APNG. No synthetic spin. Idle background is green. Exact duplicate frames and long timing holds are trimmed; a perfect one-revolution loop requires selecting the correct range from the original file.
- Observed: `xvfb-run -a python -m unittest discover -s tests -v` (Linux Python 3.13.5) passed all 11 tests including real fixture frame identity/order, hold trimming, static-file rejection, actionable missing-AI diagnostic, GUI rendering/worker failure, source switching/export, and CPU DSP. Animated fixture is synthetic test artwork, not the actual cat animation. Windows CUDA inference not tested.


## 2.5 update

- F-009 (P2, observed source input): original 103-frame GIF contains long stationary holds and genuine motion in frames 24–69. Bundled frames 26–69 at 30 ms, original frame 0 idle, no artificial rotation. Source-derived frames resized, not recreated. Tests check the actual 44-frame asset and wraparound while a worker runs.
- F-010 (P1, source-verified): independent nearest-sample selection permitted arbitrarily long runs of A. Varied mode now penalizes repetition, caps contiguous runs at two same-family events, and prioritizes absent vowel families after four events. Cycle is deterministic and acoustic mode preserves prior matching behavior. No timing/pitch changes are made by style selection.
- F-011 (P1, source-verified): former -30 dB relative gate and permissive gap bridging could retain pitched background bleed. Default -22 dB and adaptive RMS floor plus uncertainty checks now mask analysis frames; interpolation only crosses energetic short gaps. Synthetic six-syllable regression includes persistent tonal leak and broadband noise, verifies zero rendered cat samples in quiet intervals and correct timing/pitch. Mocked neural output verifies shared gating independently of model inference. Real Slipknot vocals not supplied; loud bleed and quiet legitimate vocals remain an unavoidable tradeoff.
- Kept existing CUDA constraints and setup/repair entrypoints from 2.4; no new dependencies. Windows target CUDA installation/model execution not run in this environment.

Fresh 2.5 checks: `python -m compileall -q oiia tests`, `python -m oiia.preflight` (core only), and `xvfb-run -a python -m unittest discover -s tests -v`: passed, 16 tests, no skips. All 44 resized bundled frames compared byte-for-byte with the source GIF frames.

## Windows portable EXE build kit

- Delivery: source build kit, not precompiled Windows binary. New native GUI launcher, private runtime copy, bundled FFmpeg, and packaged smoke entry. The existing source installer is unchanged. No package version resolution during build.
- Fresh local checks: Linux/Python 3.13, `xvfb-run -a python -m unittest discover -s tests -v`: 18 tests passed (16 existing and two new packaging contract tests). `python -m compileall -q oiia packaging tests`: passed. Fake runtime fixture verifies app-only packages, private `_pth`, no copied virtualenv config, rejection of external package paths; it is not a Windows build.
- Unverified: actual Windows compilation and portable CPython, native DLL resolution, target NVIDIA inference. The Windows builder requires the source CUDA preflight and the packaged EXE smoke (CUDA provider, bundled executable checks, Tk animation, actual CPU FLAC/MIDI render) to pass before publishing `dist\OIIA Studio`. Full-song neural inference is not covered by that smoke. No single-file bundle, signing, or redistribution clearance is provided.


## 2.6 release checks

Verdict: source preview; insufficient evidence for a production release. The shipped source fixes demonstrable synthesis discontinuities, but no user-reported song or Windows installer/GPU was available for audition or validation.

| ID | Status | Evidence / remaining scope |
|---|---|---|
| F-009 | Fixed in source; synthetic observed | `engine.py:render_event/render`: extreme low pitch grain coverage, phase integration, smoothed envelope, overlapping transitions. Low-pitch RMS and pitch, deterministic workers, boundary energy tests. Actual singing and metal screaming unverified. |
| F-010 | Partially mitigated | `engine.py:analyze`: brief energetic pitch holes recovered only with bounded uncertainty and compatible anchors; noise fixture passes. More sustained unvoiced segments still omitted. |
| F-011 | Investigated | `engine.py:blend`: constant linear gain only (existing behavior); new backing export for isolation. Synthetic high-frequency backing arithmetic test passes. Treble loss in supplied song not reproduced; separation artifacts possible. |
| F-012 | Fixed in source; observed | `gui.py` and `progress.py`: session logs persist in user data, live bounded view, save action, actual stage counters and indeterminate stages. GUI integration test verifies log and progress. Not a complete capture of all third-party native logging. |
| F-013 | Improved; measured | `engine.py:features`: batched LPC matches scalar within 1e-8 fixture tolerance. 60-second synthetic white-noise fixture, 6000 frames, 3 runs each on this Linux host: scalar median 1.519s; batched 1 worker 0.089s; batched 4 workers 0.065s. Isolated CPU stage, not whole-song throughput. Threading per-event was slower on an earlier 300-event synthetic test; default auto conservatively uses one worker. No GPU throughput claims. |
| F-014 | Implemented, Windows unverified | `packaging/Studio.wxs`, `build_msi.py`, `updater.py`: per-machine x64 installation, stable upgrade code, local newer MSI family/version check, external CABs, writable user data, visible Windows Installer. Mocked metadata tests pass. WiX build, real MSI metadata, UAC, install, upgrade, rollback and uninstall unrun. Unsigned; no online update source. |

Tests: `xvfb-run -a python -m unittest discover -s tests -v`; `python -m compileall -q oiia tests packaging`; clean extraction smoke. Actual Windows EXE/MSI must be built and validated locally. Old findings about CPU/GPU scope, no cancellation, cache growth, source separation, and redistribution remain applicable. No claims of bit-perfect instrumental decoding, universal phoneme fidelity, or complete lyrics removal.

## 2.7 release checks

Scope: source upgrade of the supplied 2.6 kit, retaining its native GUI, real cat animation, logging, portable build and MSI update family. Verdict: **insufficient evidence for production quality**; CPU regression tests observed, Windows GPU and actual human rap quality unverified.

- F-009 (P1, `engine.analyze`): pitch/vowel changes triggered repeated events in rap/hybrid. Fixed in source: only energy-valley reattacks or voiced boundaries split acoustic rap/hybrid. Optional local Whisper word timing overrides those cuts within estimated words. Observed on a controlled 22-semitone glide and mocked two-word timing with two internal gaps; actual Whisper inference not exercised.
- F-010 (P1, `engine.adaptive_gate`, `render_event`, `neural.track`): global energy threshold and global gain suppressed quiet passages. Fixed: local reference, floor guard, confidence-based opening, hysteresis and bounded event-level gain. Observed on real sample-bank signals with background noise, quiet events at 2.5% amplitude (about -32 dB) relative to loud events: auto retained all four, manual retained two, silent interval remained digital silence. Not proof of perfect speech detection; weak/noisy, unvoiced or polyphonic performances can still be missed.
- F-011 (P2, `engine.choose_sample`, GUI): four separate acoustic candidates; EE/IH explicitly labeled, repeat penalty distinguishes exact samples. Observed nearest-sample selection of each I variant at matched pitch. No phoneme benchmark.
- F-012 (P2, `paths.VERSION`, `gui.about`, MSI docs): version 2.7.0 shared by title/footer/About, CLI/project source and MSI packaging. MSI build and install not executed on Linux.
- Fresh local check: `xvfb-run -a python -m unittest discover -s tests -v` passed 29 tests, including real aligned-stem CPU renders, noise/style, export, GUI animation/logging, and new word/gate tests. `python -m compileall -q oiia tests` passed. Optional model calls are mocked; no Windows CUDA, actual model download/inference, or human rap audition. No new measured whole-track speedup claimed.
- Open risks: optional Whisper model inference and installation on target CUDA stack, accuracy of lexical timestamps under music/rap, quiet vocal versus noise ambiguity, and absolute word coverage. Exact one-event-per-word is only as good as recognized spans and accepted voiced evidence. Existing 2.6 limitations still apply. Build kit is not a compiled EXE or MSI.

## 2.7.1 cleaned sample bank

Replaced `samples/o.wav`, `i.wav`, `i2.wav`, and `a.wav` with exact bytes from the supplied `ooiiaa sounds.zip`. All are stereo 44.1 kHz; the renderer downmixes to mono for sample analysis as before. O/AA are about 195 ms, EE/IH about 125 ms. Detected native F0 (Hz): O 286.66, EE 309.59, IH 311.60, AA 328.03. All have sufficient pitch marks and distinct acoustic profiles for the current engine. Alternate bank keeps legacy O/EE/AA and shares new IH; default `sampler` uses only the four cleaned recordings. Version incremented to 2.7.1 for MSI upgrade ordering; UpgradeCode unchanged.

Fresh Linux/Python 3.13 checks: `xvfb-run -a python -m unittest discover -s tests -v` (29 passed); `python -m compileall -q oiia tests packaging` (passed); actual aligned-stem CLI render of the bundled synthetic demo using YIN/CPU/acoustic word timing (8 seconds, 10 events, FLAC/MIDI/cat stem generated). Existing tests include target pitch, quiet word recovery, EE/IH distinction, and GUI. These do not establish perceived quality on human singing or rap; Windows EXE/MSI and neural inference not tested in this update.

## 2.8.0: optional managed AI runtime / core-only packaging

**Verdict: insufficient evidence for production release.** Implemented a clean core-only Windows portable build/MSI path, per-user runtime selection and compatibility manifest, independently installed CPU/GPU packages, child-process neural inference, logs/download progress/cancel and transactional runtime publication. The 2.7.1 audio engine, cleaned samples and animation are retained. Windows-only package installation, runtime DLL loading, model execution and MSI upgrades are not observed in this environment.

- **F-009 (P1; build/installer):** `packaging/build_portable.py:copy_runtime` and `build-windows-exe.bat` no longer harvest the GPU-heavy source venv. Dedicated `.venv-core`, refusal of AI packages, core-only portable smoke. Offline fake-runtime test verifies copied private paths and rejection of contaminated environment. Windows build unrun.
- **F-010 (P1; runtime lifecycle):** `oiia/runtime.py:install_candidate` installs into a fresh directory and writes the active manifest only after native checks. Tests verify failure/cancel keeps the previous pointer and removes the unpublished candidate. Old verified directories intentionally retained; no automatic disk reclamation or power-loss orphan cleanup. The per-user install lock and Windows process-tree cancellation are source-verified, not executed on Windows.
- **F-011 (P1; dependency resolution):** matching Torch trio pinned to CPU or cu128, ORT 1.22.0, separator 0.49.0, CREPE 0.0.24 and Whisper 20250625. Both pip phases constrained. Direct requirements/ABI fingerprint stable across ordinary app releases. No fully hash-locked transitive wheel manifest or signed feed. Package verification exercises Torch/ONNX/CREPE on the selected device and imports separator/Whisper; actual separation and Whisper models remain untested. Real Windows installation could expose package or DLL compatibility failures.
- **F-012 (P2; GUI/observability):** AI Runtime first-launch choice, skip, cached manifest state, explicit verify/repair, per-package raw byte progress and cancellation. No overall download size estimate beyond conservative free-space guidance. No automatic online MSI updates. CPU-only and NVIDIA choice independent; system driver is required for CUDA and PyTorch's private CUDA 12.8 libraries are downloaded when needed, not taken from arbitrary OS CUDA installations.
- **F-013 (P2; IPC):** separation, CREPE and Whisper use separate runtime interpreter on Windows. Pitch arrays use NumPy with pickle disabled, word intervals use JSON. Full-track temporary files add disk I/O; no speedup claimed. Existing Linux path remains unchanged. Tests exercise mock managed worker output and live child process log/cancellation; actual Windows IPC execution unverified.

Fresh checks: Linux Python 3.13, Xvfb, CPU DSP. See final command ledger below. No Windows binaries, signed artifacts, dependency advisory scan, or production audio listening tests were produced. Previous release notes are historical and their installation instructions are superseded by README/PORTABLE/INSTALL-MSI for 2.8.0.

Command ledger (fresh): `python -m compileall -q oiia packaging tests` passed; `xvfb-run -a python -m unittest discover -s tests -v` passed all 35 tests (no skips). Includes six new cases: opt-out/cache/fingerprint, rollback/cancel, live subprocess cancellation/logging, mock managed pitch and word IPC, download progress and first-launch runtime preferences. Extended existing packaging test rejects AI contamination; MSI version test updated for 2.8.0. The clean archive extraction repeats the suite before delivery. No hardware-based inference or Windows dependency install was performed.

## 2.8.2 Python 3.11 build hotfix

- Corrected the same-quote f-string in `oiia/runtime.py` that caused the reported Windows Python 3.11 syntax failure. Audited 30 Python source files for same-quote nesting using Python 3.13 tokenization; no remaining instances found. This is a targeted audit, not a substitute for running Python 3.11.
- Added source compilation before dependency installation in the batch builder, and before staging in the direct builder. Both run under the actual build interpreter. Existing packaged EXE self-test remains mandatory.
- Added real child-process failures with and without diagnostic output. Linux/Python 3.13.5: all 42 tests passed with Xvfb, and source compilation passed for all 30 files. Actual Python 3.11 execution, Windows build, MSI and GPU verification are not available here.
- Version bumped to 2.8.2; runtime ABI and dependency pins unchanged.

## 2.8.3 MSI recovery and Toolkit detection

- The old advertised shortcut and external cabinets are plausible causes of MSI self-repair/configuration loops, not a confirmed diagnosis of the user's machine. New non-advertised direct launcher shortcut, embedded cabinets, major upgrade scheduling and installer diagnostic script. Build verifies administrative extraction file-by-file (SHA-256) and runs its extracted launcher smoke test before publishing. Administrative extraction is not an actual per-machine install or upgrade; Windows WiX build, repair, upgrade, and Start menu launch remain untested.
- Toolkit detection now reads machine/user CUDA_PATH variables from the registry, supports bin and bin/x64 nvcc, and reports the compiler version and runtime DLL presence separately from verified AI environment status. No packages are downloaded for this check. Native CUDA DLL version, loaded paths and actual AI inference must still pass before system mode is activated. No compatible system-linked Torch/ONNX binary is included; ordinary private CUDA Torch builds may be rejected in strict system mode. Existing GPU environment reuse is a separate route.
- Local checks: 45 unittest cases passed under Xvfb/Python 3.13.5, including mock 13.5 Toolkit discovery and missing/corrupt extracted payload checks. All 31 Python source files parse with Python 3.11 grammar via ast.parse(feature_version=(3,11)). Actual CUDA 13.5 and Windows execution are unverified. Runtime ABI unchanged; core MSI version 2.8.3.

## 2.8.4: picker-free runtime setup

- The user reported exit 106, `No pyvenv.cfg file`, from a selected external interpreter. This is consistent with an orphaned Windows virtual-environment launcher; the exact selected path is unknown. Normal setup now offers managed GPU, CPU and stem-only modes without Python or Toolkit pickers. Previously verified legacy external/system environments remain eligible for no-download re-verification; fresh strict system-linked environments are not provisioned. Toolkit detection remains informational and cannot substitute for Torch/ONNX.
- Managed setup clones the standalone Python already bundled with the MSI, rejects an incomplete source, probes Python 3.11 prefix and pip location before downloading and after restoring isolation, and uses a populated app cache or existing Windows pip cache in place. The MSI/EXE smoke test now exercises the same clone with no AI packages or network. The GUI prompts for setup before full-song analysis without an active runtime or explicit neural analysis; aligned stems remain available. No ABI or dependency pin changes.
- Linux/Python 3.13.5 Xvfb suite: 49 passed, no skips. New tests cover picker-free setup, pre-job readiness, orphaned venv rejection, cache selection, and clone contract (fake Windows payload). Windows native clone execution, actual GPU package installation/inference, MSI installation/upgrade, exact cache hit rates and audio quality on the user's tracks remain unverified. This is a build kit, not a compiled Windows binary.

## 2.8.5 runtime detection and recovery
- Managed GPU and CPU statuses explicitly refer to AI packages, not system CUDA.
- Detect missing registration with existing managed files and verify before re-registering; no pip or implicit fallback installation on recovery failure.
- Previously verified or exact pinned package metadata candidates only, inside the managed runtime directory. Never scans arbitrary Python installations.
- Existing MSI shortcut/upgrade logic unchanged in this release. Windows target upgrade and native GPU verification remain untested by the author; use install-with-log.ps1 to diagnose installation failures.

Validation: 54 Linux/Xvfb tests passed, including GUI recovery consent and mocked native verification; 33 Python files parsed with Python 3.11 grammar.


## 2.8.7 footer, throughput and octave-low repair

- Root targets 1080x1020 client area, constrained by screen dimensions. The edit/status/footer group packs first at the bottom, and the upper controls scroll when they would crowd the log pane. The bar height follows its font metrics. A Linux Tk test checks the visible progress bar and notes/log pane at 1080x1020 and 950x820 with enlarged Tk scaling. Windows DPI/taskbar/theme behavior remains unverified.
- Tqdm iteration throughput is relabeled `oiias per second` in the on-screen log and status; the separation bar includes the current rate, and resets when the stage changes. Original saved diagnostics are unchanged. This is an iteration rate, not measured cat-syllable throughput.
- Accepted pitch frames from either YIN or CREPE undergo a bounded waveform comparison at the estimated period, half and quarter periods, with fractional lags and a three-frame persistence check. This fixes evidence-supported one/two-octave-low estimates before gap repair and segmentation. It preserves gate decisions, true low notes and pitch glides; ambiguous vocals or separation artifacts may remain wrong. No arbitrary song-wide register clamp or transposition. The actual user's rap track was unavailable.
- Regression tests: 55 injected octave-low frames recovered; genuine 65 Hz note with louder second harmonic retained; genuine two-octave change and glide retained; mocked rap pitch tracking plus actual synthesis retains a single event and the expected rendered F0 through the corrected region. Prior gate tests retained, including the octave-ambiguous weak note fixture. Local synthetic 60-second all-voiced pitch repair took about 0.64 s (one run, not full-song performance).
- 64 unittest cases passed under Linux/Python 3.13.5 with Xvfb, no skips. 35 Python files parsed with Python 3.11 grammar. Native Windows build/MSI/upgrade and CUDA inference remain untested. No AI dependency, runtime ABI, cache, or model changes. This is a build kit, not a compiled installer.

## 2.8.8 project branding

- User-supplied logo and banner plus the earlier real application screenshot copied byte-for-byte into `assets/readme/`. The README wordmark trims whitespace only; the icon is cropped from the supplied green badge (not a generated replacement).
- 512 px RGBA icon with transparent corners and a ten-resolution DIB-backed ICO (16, 20, 24, 32, 40, 48, 64, 96, 128, 256 px).
- Core portable build copies the root `assets/` tree and passes `/win32icon` to the C# launcher compiler. Tk loads multi-size PNG images for the actual GUI process; the portable smoke test checks this. The stable AppUserModelID `OIIAStudio.Desktop` is set before Tk launch and also assigned to the non-advertised MSI shortcut. MSI icon and ARPPRODUCTICON reference the embedded launcher icon.
- Test run: Linux / Python 3.13.5, Xvfb, 70 tests passed (no skips), including six branding tests. All 35 Python files parse with Python 3.11 grammar. Compiler invocation and WiX authoring tested structurally, not by compiling on Windows. Actual Windows icon rendering, MSI upgrade, Start menu and taskbar pin behavior require Windows testing. Cached taskbar pins may need unpinning/re-pinning after upgrade.
- No AI runtime, audio, or cache compatibility change; no remote repository push. Verify mascot redistribution rights before public release.

## 2.8.9 full-square program icon

- Replaced the logo-derived badge with the user-approved standalone green-cat artwork from the preceding image generation. The exact 1254 × 1254 PNG is retained as `assets/icon/oiia-studio-source.png`; the 512 × 512 window asset and ten DIB-backed ICO sizes are Lanczos resizes of that artwork, with no cropping, rounding, text overlays, or further generation. Green corners are fully opaque. Original README artwork and actual screenshot remain unchanged.
- Existing EXE compiler, Tk window, direct MSI shortcut, Installed Apps icon and AppUserModelID integration use the replacement assets at their existing paths. Version bumped to 2.8.9; MSI upgrade family and AI runtime ABI unchanged.
- Linux/Python 3.13.5: 70 tests passed with Xvfb, including pixel-exact resize/ICO checks, Tk icon loading, compiler flags, shortcut wiring and Python 3.11 grammar parsing. Windows C# compilation, MSI installation and shell rendering remain unverified. This is the complete source/build kit, not a precompiled Windows installer. No remote repository push.
