# Run from the generated MSI folder, under the normal user account.
$ErrorActionPreference = 'Stop'
$packages = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.msi' -File)
if ($packages.Count -ne 1) { throw 'Expected exactly one MSI beside this script.' }
$logs = Join-Path $env:LOCALAPPDATA 'OIIAStudio\logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$log = Join-Path $logs ('msi-install-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
$argsLine = '/i "' + $packages[0].FullName + '" /qb! /norestart /L*v "' + $log + '"'
$p = Start-Process -FilePath "$env:WINDIR\System32\msiexec.exe" -ArgumentList $argsLine -Wait -PassThru
Write-Host "Windows Installer exit code: $($p.ExitCode)"
Write-Host "Log: $log"
if ($p.ExitCode -eq 3010 -or $p.ExitCode -eq 1641) { Write-Host 'Restart Windows before launching.'; exit $p.ExitCode }
if ($p.ExitCode -ne 0) { throw "Installation failed. Inspect $log" }
$exe = Join-Path $env:ProgramFiles 'OIIA Studio\OIIA-Studio.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Installer returned success but launcher is missing: $exe" }
Write-Host "Installation complete. Launching $exe"
Start-Process -FilePath $exe
