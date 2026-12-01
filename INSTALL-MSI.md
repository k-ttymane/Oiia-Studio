# Windows MSI build and upgrades (2.8.9)

1. Update the source folder with this ZIP. Build the core EXE first using `build-windows-exe.bat` (see PORTABLE.md). No CUDA installation needed for the build.
2. Install .NET 8 SDK if necessary, then in PowerShell:

```powershell
dotnet tool install --global wix --version 5.0.2
```

If WiX 5 is already installed, skip that command. Run `build-windows-msi.bat`. It uses the freshly built core EXE, validates its version and runs its core smoke test, then builds the MSI with WiX 5.

Output: `dist\OIIA-Studio-2.8.9-MSI\OIIA-Studio-2.8.9-x64.msi` (embedded cabinets, no external CAB files). Run `powershell -ExecutionPolicy Bypass -File .\install-with-log.ps1` from the MSI output folder to install with a diagnostic log, or double-click the MSI to install to `C:\Program Files\OIIA Studio` (UAC approval); launch via Start menu. Runtime setup runs later, under the ordinary user's account. CUDA packages/models are not MSI contents. Size depends on the local FFmpeg and Python/core wheel sizes; measure the result before distributing.

The stable UpgradeCode is unchanged. Future releases must increment VERSION and rebuild the core payload; choose **Install update MSI…** inside Studio to select a newer local installer. The app checks family and version, asks for approval, opens Windows Installer and closes. The MSI replaces application files; it does not touch `%LOCALAPPDATA%\OIIAStudio`. An unchanged AI compatibility fingerprint reuses the runtime. New incompatible runtime requirements prompt for consent. No silent online updates, signing or trusted release feed is implemented. MSI properties alone do not authenticate publishers. Use only trusted installers .

## Windows acceptance checks before distribution

- Fresh Windows account with no Python, Torch or FFmpeg on PATH: install MSI, choose existing stems, render demo stems, export FLAC and MIDI, close/reopen with no AI prompts. No network needed for stem-only processing.
- Open AI Runtime, select CPU, verify/download; run a full-song split and word timing. Check logs and cancel an install from a clean profile.
- On NVIDIA hardware with system CUDA, confirm Toolkit detection is separate from managed AI readiness. Verify no Python picker appears; select managed GPU and check that the bundled Python clone and pip are verified before downloads. Previously verified legacy environments may be reverified without downloads; broken venv launchers must be rejected.
- On NVIDIA hardware, select private GPU, confirm real Torch/ONNX/CREPE checks and run a full-song split. Check that no CPU fallback is reported for CUDA.
- Reopen Studio, confirm compatible runtime reuse; verify cached runtime again. Interrupt a repair and check the old runtime remains usable. Test a clean GPU runtime install on a machine without system CUDA Toolkit.
- Build a newer MSI version with the same runtime ABI; upgrade the installed program, verify old AI pointer and models unchanged. Verify downgrade rejection, uninstallation and reinstallation.

These target-machine checks have not been run here. Runtime downloads may involve several GB and optional models download separately. See RELEASE-CHECKS.md for observed offline tests and limitations.

The 2.8.9 launcher includes the lime-green cat icon. The MSI direct Start menu shortcut and Apps & Features entry use the same embedded icon. If an old taskbar pin still shows the previous icon after upgrading, unpin it and pin the new Start menu entry.
