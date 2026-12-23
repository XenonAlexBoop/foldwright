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
foreach ($w in 1, 2, 2, 3, 3, 4, 5, 7, 10, 20) { & "$here\windows_close.ps1" -Exe "$app\Foldwright.exe" -Arg "--busy" -Wait $w -Name "installed, searching ${w}s" }
& "$here\windows_close.ps1" -Exe "$app\Foldwright.exe" -Arg "--busy" -Wait 100 -Name "installed, search finished"
$env:PATH = $old
# upgrade while the program is open: the installer closes it
Start-Process "$app\Foldwright.exe"; Start-Sleep 6
Install
if (Get-Process Foldwright -ErrorAction SilentlyContinue) { throw "The old copy was still running after the upgrade" }
"upgraded while open"
# the app's own update button, with a pretend newer release served from this computer
$feed = "$env:RUNNER_TEMP\feed"; mkdir $feed -Force | Out-Null; Copy-Item $Setup $feed
$hash = (Get-FileHash "$feed\Foldwright-Setup.exe" -Algorithm SHA256).Hash.ToLower()
$kept = "$env:APPDATA\Foldwright\drawing-before-update.json"
function Feed($h) { @{ tag_name = "v99.0.0"; assets = @(@{ name = "Foldwright-Setup.exe"; digest = "sha256:$h"; browser_download_url = "http://127.0.0.1:8765/Foldwright-Setup.exe" }) } | ConvertTo-Json -Depth 5 | Set-Content "$feed\feed.json" -Encoding ascii }
$web = Start-Process python -ArgumentList "-m","http.server","8765","--bind","127.0.0.1","--directory",$feed -PassThru -WindowStyle Hidden
Start-Sleep 2
$log = "$app\unins000.dat"; $stamp = (Get-Item $log).LastWriteTimeUtc
Feed ("0" * 64)                          # a file that doesn't match must not be installed
$a = Start-Process "$app\Foldwright.exe" -ArgumentList "--test-update","http://127.0.0.1:8765/feed.json" -PassThru
Start-Sleep 15
if ($a.HasExited -or (Get-Item $log).LastWriteTimeUtc -ne $stamp) { throw "A damaged download was installed" }
$a | Stop-Process -Force; Start-Sleep 1
"damaged download refused"
Feed $hash
$a = Start-Process "$app\Foldwright.exe" -ArgumentList "--test-update","http://127.0.0.1:8765/feed.json" -PassThru
if (-not $a.WaitForExit(60000)) { throw "The app did not close for its update" }
$new = $null
for ($i = 0; $i -lt 300 -and -not $new; $i++) { Start-Sleep -Milliseconds 300; $new = Get-Process Foldwright -ErrorAction SilentlyContinue | Where-Object { $_.Id -ne $a.Id -and $_.MainWindowHandle -ne 0 } }
if (-not $new) { throw "The app did not open again after its update" }
if ((Get-Item $log).LastWriteTimeUtc -eq $stamp) { throw "Nothing was installed" }
Start-Sleep 3
if (Test-Path $kept) { throw "The drawing was not brought back" }
"updated itself and opened again"
$new | Stop-Process -Force; $web | Stop-Process -Force; Start-Sleep 1
$p = Start-Process "$app\unins000.exe" -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART" -PassThru -Wait
for ($i = 0; $i -lt 50 -and (Test-Path $app); $i++) { Start-Sleep -Milliseconds 300 }
if (Test-Path $app) { throw "Left behind after uninstalling: $((Get-ChildItem $app -Recurse | Select-Object -First 5).FullName -join ', ')" }
if (Test-Path "$([Environment]::GetFolderPath('Desktop'))\Foldwright.lnk") { throw "The shortcut was left behind" }
"uninstalled, nothing left"
