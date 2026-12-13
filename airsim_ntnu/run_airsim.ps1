# Launch AirSim Blocks with the NTNU active-perception settings and run evaluation or showcase clips.
# Examples:
#   pwsh airsim_ntnu\run_airsim.ps1 -Mode showcase -Record
#   pwsh airsim_ntnu\run_airsim.ps1 -Mode eval -Obstacles "0,10,20,30" -Episodes 15
param(
  [string]$Blocks = "$env:USERPROFILE\AirSimEnvs\Blocks\WindowsNoEditor\Blocks.exe",
  [ValidateSet("eval", "compare", "showcase")]
  [string]$Mode = "showcase",
  [string]$Policies = "teacher,dagger_r4,bc",
  [string]$Obstacles = "0,10,20,30",
  [int]$Episodes = 10,
  [int]$Seed = 100,
  [switch]$Record,
  [switch]$Show,
  [switch]$FixedBox,
  [switch]$NoCeiling,
  [string]$OutDir = ""
)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$py = Join-Path $root "demo\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Demo venv not found at $py" }
$settings = Join-Path $here "airsim_settings.json"

$startedBlocks = $false
if (-not (Get-Process Blocks -ErrorAction SilentlyContinue)) {
  if (-not (Test-Path $Blocks)) { throw "Blocks.exe not found at $Blocks" }
  Start-Process -FilePath $Blocks -ArgumentList @("-ResX=1280", "-ResY=720", "-windowed", "-settings=`"$settings`"")
  $startedBlocks = $true
  Write-Host "Waiting for AirSim API on 127.0.0.1:41451 ..."
  for ($i = 0; $i -lt 60; $i++) {
    if ((Test-NetConnection 127.0.0.1 -Port 41451 -WarningAction SilentlyContinue).TcpTestSucceeded) { break }
    Start-Sleep 1
  }
  Start-Sleep 3
}

$argsList = @((Join-Path $here "runner.py"), "--mode", $Mode, "--policies", $Policies, "--obstacles", $Obstacles, "--episodes", $Episodes, "--seed", $Seed)
if ($Record) { $argsList += "--record" }
if ($Show) { $argsList += "--show" }
if ($FixedBox) { $argsList += "--fixed_box" }
if ($NoCeiling) { $argsList += "--no_ceiling" }
if ($OutDir -ne "") { $argsList += @("--out_dir", $OutDir) }

Push-Location $root
& $py @argsList
Pop-Location
