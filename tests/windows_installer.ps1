# Installs, runs, closes, upgrades and removes Foldwright, checking that nothing is left behind.
param([string]$Setup = "installer/Foldwright-Setup.exe")
$ErrorActionPreference = "Stop"
$here = Split-Path $MyInvocation.MyCommand.Path
$app = "$env:LOCALAPPDATA\Programs\Foldwright"
function Install { $p = Start-Process $Setup -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART","/CURRENTUSER" -PassThru -Wait; if ($p.ExitCode) { throw "Setup failed: $($p.ExitCode)" } }
Install
if (-not (Test-Path "$app\Foldwright.exe")) { throw "Not installed where expected" }
if (-not (Test-Path "$([Environment]::GetFolderPath('Desktop'))\Foldwright.lnk")) { throw "No desktop shortcut" }
# the program works with no Python in reach
$old = $env:PATH; $env:PATH = "C:\Windows\System32;C:\Windows"
$p = Start-Process "$app\Foldwright.exe" -WorkingDirectory $env:RUNNER_TEMP -ArgumentList "--self-test","selftest" -PassThru
if (-not $p.WaitForExit(240000)) { $p.Kill(); throw "The program did not finish" }
"self-test: " + (Get-Content "$env:RUNNER_TEMP\selftest\ok.txt")
1..3 | ForEach-Object { & "$here\windows_close.ps1" -Exe "$app\Foldwright.exe" -Name "installed, idle $_" }
foreach ($w in 2, 5, 10, 20) { & "$here\windows_close.ps1" -Exe "$app\Foldwright.exe" -Arg "--busy" -Wait $w -Name "installed, searching ${w}s" }
& "$here\windows_close.ps1" -Exe "$app\Foldwright.exe" -Arg "--busy" -Wait 100 -Name "installed, search finished"
$env:PATH = $old
# upgrade while the program is open: the installer closes it
Start-Process "$app\Foldwright.exe"; Start-Sleep 6
Install
if (Get-Process Foldwright -ErrorAction SilentlyContinue) { throw "The old copy was still running after the upgrade" }
"upgraded while open"
$p = Start-Process "$app\unins000.exe" -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART" -PassThru -Wait
for ($i = 0; $i -lt 50 -and (Test-Path $app); $i++) { Start-Sleep -Milliseconds 300 }
if (Test-Path $app) { throw "Left behind after uninstalling: $((Get-ChildItem $app -Recurse | Select-Object -First 5).FullName -join ', ')" }
if (Test-Path "$([Environment]::GetFolderPath('Desktop'))\Foldwright.lnk") { throw "The shortcut was left behind" }
"uninstalled, nothing left"
