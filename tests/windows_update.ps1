# Updates real older releases while things go wrong, and checks that a working program is always left.
param([string]$Setup = "installer/Foldwright-Setup.exe")
$ErrorActionPreference = "Stop"
$app = "$env:LOCALAPPDATA\Programs\Foldwright"; $exe = "$app\Foldwright.exe"
$new = "_internal-" + (Get-Content VERSION).Trim()
$silent = "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER"
function Get-Release($v) {
  $d = "$env:RUNNER_TEMP\$v"
  if (-not (Test-Path $d)) { gh release download $v --repo $env:GITHUB_REPOSITORY --pattern Foldwright-Setup.exe --dir $d; if ($LASTEXITCODE) { throw "No $v" } }
  "$d\Foldwright-Setup.exe"
}
function Stop-App { Get-Process Foldwright* -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$app*" } | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep 1 }
function Reset { Stop-App; if (Test-Path "$app\unins000.exe") { Start-Process "$app\unins000.exe" -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES" -Wait; Start-Sleep 3 }; Remove-Item $app -Recurse -Force -ErrorAction SilentlyContinue }
function Works {
  Remove-Item "$env:RUNNER_TEMP\st" -Recurse -Force -ErrorAction SilentlyContinue
  $p = Start-Process $exe -WorkingDirectory $env:RUNNER_TEMP -ArgumentList "--self-test","st" -PassThru
  if (-not $p.WaitForExit(120000)) { $p.Kill(); return $false }
  Test-Path "$env:RUNNER_TEMP\st\ok.txt"
}
function Check($name, [switch]$leftovers) {
  Stop-App
  if (-not (Test-Path "$app\$new\base_library.zip")) { throw "$name : the new version is not there" }
  if (-not (Works)) { throw "$name : the program does not run" }
  $old = @(Get-ChildItem $app | Where-Object { $_.Name -notin $new, "Foldwright.exe", "unins000.exe", "unins000.dat" })
  if ($old -and -not $leftovers) { throw "$name : left behind $($old.Name -join ', ')" }
  "OK  $name"
}
# opens the program again and again while $script runs, like someone who doesn't want to wait
function Impatient($file, $list) {
  $p = Start-Process $file -ArgumentList $list -PassThru
  while (-not $p.HasExited) { try { Start-Process $exe -ErrorAction Stop } catch {}; Start-Sleep -Milliseconds 700 }
  "    setup ended with $($p.ExitCode)"
}

# what went wrong before 4.6.1: shown, not judged
Reset; Start-Process (Get-Release v4.4.0) -ArgumentList $silent -Wait
Impatient (Get-Release v4.6.0) $silent
Stop-App
"    4.4.0 -> 4.6.0 while being opened again: base_library.zip there $(Test-Path "$app\_internal\base_library.zip"), works $(Works)"

foreach ($v in "v4.4.0", "v4.6.0") {
  Reset; Start-Process (Get-Release $v) -ArgumentList $silent -Wait
  Start-Process $exe; Start-Sleep 6
  Start-Process $Setup -ArgumentList $silent -Wait
  Check "$v, open during the update"

  Reset; Start-Process (Get-Release $v) -ArgumentList $silent -Wait
  Impatient $Setup $silent
  Start-Process $Setup -ArgumentList $silent -Wait
  Check "$v, opened again and again during the update, then once more"
}

Reset; Start-Process (Get-Release v4.4.0) -ArgumentList $silent -Wait
Impatient $Setup $silent
Check "opened again and again" -leftovers

# a copy that can't be closed holds the old files: here another program holds them
Reset; Start-Process (Get-Release v4.4.0) -ArgumentList $silent -Wait
$held = "Foldwright.exe", "_internal\python312.dll", "_internal\PySide6\Qt6Core.dll" | ForEach-Object { [IO.File]::Open("$app\$_", "Open", "Read", "Read, Delete") }
$held += [IO.File]::Open("$app\_internal\numpy\_core\_multiarray_umath.cp312-win_amd64.pyd", "Open", "Read", "Read")
Start-Process $Setup -ArgumentList $silent -Wait
Check "old files held by something else" -leftovers
$held | ForEach-Object { $_.Close() }
Start-Process $Setup -ArgumentList $silent -Wait
Check "leftovers cleared by the next install"

# the state 4.6.0 could leave: libraries without the rest, and an error window still open
Reset; Start-Process (Get-Release v4.4.0) -ArgumentList $silent -Wait
Get-ChildItem "$app\_internal" -Recurse -File | Where-Object { $_.Extension -notin ".dll", ".pyd" } | Remove-Item -Force
Start-Process $exe; Start-Sleep 4
"    error window: $((Get-Process Foldwright -ErrorAction SilentlyContinue).MainWindowTitle)"
Start-Process $Setup -ArgumentList $silent -Wait
Check "a half deleted program is repaired"

# a setup stopped half way leaves the old version whole
Reset; Start-Process (Get-Release v4.4.0) -ArgumentList $silent -Wait
$p = Start-Process $Setup -ArgumentList $silent -PassThru
for ($i = 0; $i -lt 400 -and -not (Test-Path "$app\$new"); $i++) { Start-Sleep -Milliseconds 50 }
Get-Process | Where-Object { $_.ProcessName -like "Foldwright-Setup*" } | Stop-Process -Force
Start-Sleep 1
if (-not (Works)) { throw "Stopping the setup half way broke the old version" }
"OK  setup stopped half way, the old version still works"
Start-Process $Setup -ArgumentList $silent -Wait
Check "and the next update goes through"
Reset
