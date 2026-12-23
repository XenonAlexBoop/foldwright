# Starts the program, closes its window the way a person does, and checks that nothing is left:
# no process, no temporary folder, and the program file can be deleted.
param([string]$Exe, [string]$Arg = "", [int]$Wait = 5, [string]$Name = "test", [switch]$Report)
$Exe = (Resolve-Path $Exe).Path
$proc = [IO.Path]::GetFileNameWithoutExtension($Exe)
$before = @(Get-ChildItem $env:TEMP -Directory -Filter "_MEI*" -ErrorAction SilentlyContinue | ForEach-Object Name)
$t = Get-Date
if ($Arg) { Start-Process $Exe -ArgumentList $Arg } else { Start-Process $Exe }
$win = $null
while (-not $win -and ((Get-Date) - $t).TotalSeconds -lt 90) {
  Start-Sleep -Milliseconds 200
  $win = Get-Process $proc -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -like "Foldwright*" } | Select-Object -First 1
}
if (-not $win) { throw "$Name : no window appeared" }
$opened = ((Get-Date) - $t).TotalSeconds
Start-Sleep -Seconds $Wait
$t = Get-Date
$null = $win.CloseMainWindow()
while ((Get-Process $proc -ErrorAction SilentlyContinue) -and ((Get-Date) - $t).TotalSeconds -lt 25) { Start-Sleep -Milliseconds 200 }
$gone = ((Get-Date) - $t).TotalSeconds
$left = @(Get-Process $proc -ErrorAction SilentlyContinue)
$dirs = @(Get-ChildItem $env:TEMP -Directory -Filter "_MEI*" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin $before })
$locked = $false
try { $f = [IO.File]::Open($Exe, "Open", "ReadWrite", "None"); $f.Close() } catch { $locked = $true }
"{0,-28} window after {1,5:n1}s   gone after {2,5:n1}s   processes left {3}   temp folders left {4}   file locked {5}" -f $Name, $opened, $gone, $left.Count, $dirs.Count, $locked
$left | ForEach-Object { "      left: id $($_.Id) window '$($_.MainWindowTitle)' threads $($_.Threads.Count) cpu $($_.CPU)" }
$dirs | ForEach-Object { "      temp: $($_.Name) with $(@(Get-ChildItem $_.FullName -Recurse -File).Count) files" }
$left | Stop-Process -Force -ErrorAction SilentlyContinue
if (-not $Report -and ($left.Count -or $dirs.Count -or $locked)) { throw "$Name : something was left behind" }
