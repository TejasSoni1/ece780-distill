# Launch the AirSim Blocks GUI with the demo settings, wait for its API, then start the interactive demo.
#   pwsh demo\run_demo.ps1                 # interactive (keys listed in the policy-view window)
#   pwsh demo\run_demo.ps1 -Speed 9 -Policy B
param(
  [string]$Blocks = "$env:USERPROFILE\AirSimEnvs\Blocks\WindowsNoEditor\Blocks.exe",
  [string]$Policy = "A0", [double]$Speed = 7, [double]$Density = 1.0, [int]$Seed = 1,
  [switch]$Autostart   # fly A0 then B once as soon as the demo opens
)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$py = Join-Path $here ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
  Write-Host "Creating demo venv (Python 3.9: the airsim client needs tornado 4.x, which breaks on 3.10+)"
  uv venv --python 3.9 (Join-Path $here ".venv")
  uv pip install --python $py numpy==1.26.4 opencv-python==4.10.0.84 msgpack-rpc-python==0.4.1 setuptools wheel matplotlib
  uv pip install --python $py --no-build-isolation airsim==1.8.1
  uv pip install --python $py torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
}
if (-not (Get-Process Blocks -ErrorAction SilentlyContinue)) {
  if (-not (Test-Path $Blocks)) { throw "Blocks.exe not found at $Blocks (download Blocks.zip from github.com/microsoft/AirSim/releases/tag/v1.8.1-windows)" }
  $settings = Join-Path $here "airsim_settings.json"
  Start-Process -FilePath $Blocks -ArgumentList @("-ResX=1600", "-ResY=900", "-windowed", "-settings=`"$settings`"")
  Write-Host "Waiting for AirSim API on 127.0.0.1:41451 ..."
  for ($i = 0; $i -lt 90; $i++) {
    if ((Test-NetConnection 127.0.0.1 -Port 41451 -WarningAction SilentlyContinue).TcpTestSucceeded) { break }
    Start-Sleep 1
  }
  Start-Sleep 3
}
Push-Location $root
$extra = @(); if ($Autostart) { $extra += "--autostart" }
& $py (Join-Path $here "airsim_demo.py") --policy $Policy --speed $Speed --density $Density --seed $Seed @extra
Pop-Location
