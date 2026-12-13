$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root "demo\.venv\Scripts\python.exe"
$runner = Join-Path $root "airsim_ntnu\runner.py"
$out = Join-Path $root "results\airsim_ntnu\report_ablations"
$blocks = "$env:USERPROFILE\AirSimEnvs\Blocks\WindowsNoEditor\Blocks.exe"
$settings = Join-Path $root "airsim_ntnu\airsim_settings.json"

New-Item -ItemType Directory -Force -Path $out | Out-Null

$startedBlocks = $false
if (-not (Get-Process Blocks -ErrorAction SilentlyContinue)) {
    if (-not (Test-Path $blocks)) { throw "Blocks.exe not found at $blocks" }
    Write-Host "Starting AirSim Blocks..."
    Start-Process -FilePath $blocks -ArgumentList @("-ResX=960", "-ResY=540", "-windowed", "-settings=`"$settings`"")
    $startedBlocks = $true
    for ($i = 0; $i -lt 90; $i++) {
        if ((Test-NetConnection 127.0.0.1 -Port 41451 -WarningAction SilentlyContinue).TcpTestSucceeded) { break }
        Start-Sleep 1
    }
    Start-Sleep 3
}

Push-Location $root
try {
    Write-Host "`n[1/6] FiLM+DP v2 Memory Reset (h=0) on std30 (N=15, seeds 30200..30214)"
    & $py $runner --mode eval --preset corridor --obstacles 30 --episodes 15 --seed 200 --policies student_v2_film1ch_nogru --out_dir $out --tag v2_nogru_std30

    Write-Host "`n[2/6] FiLM+DP v2 Locked Gimbal (0 deg) on blind L-turn (N=8, seeds 16500..16507)"
    & $py $runner --mode eval --preset l_turn --obstacles 16 --episodes 8 --seed 500 --policies student_v2_film1ch_passive --out_dir $out --tag v2_passive_lturn90

    Write-Host "`n[3/6] FiLM+DP v2 No Median Filter on D455 noise (N=10, seeds 30700..30709)"
    & $py $runner --mode eval --preset corridor --obstacles 30 --episodes 10 --seed 700 --depth_noise d455 --policies student_v2_film1ch_raw --out_dir $out --tag v2_raw_d455

    Write-Host "`n[4/6] Speed Sweep 1.0 m/s (N=10, seeds 30900..30909)"
    & $py $runner --mode eval --preset corridor --obstacles 30 --episodes 10 --seed 900 --speed_scale 1.0 --policies teacher,dagger_r4,student_film_dp,student_v2_film1ch --out_dir $out --tag speed_1p0

    Write-Host "`n[5/6] Speed Sweep 1.5 m/s (N=10, seeds 30900..30909)"
    & $py $runner --mode eval --preset corridor --obstacles 30 --episodes 10 --seed 900 --speed_scale 1.5 --policies teacher,dagger_r4,student_film_dp,student_v2_film1ch --out_dir $out --tag speed_1p5

    Write-Host "`n[6/6] Speed Sweep 2.5 m/s (N=10, seeds 30900..30909)"
    & $py $runner --mode eval --preset corridor --obstacles 30 --episodes 10 --seed 900 --speed_scale 2.5 --policies teacher,dagger_r4,student_film_dp,student_v2_film1ch --out_dir $out --tag speed_2p5

    Write-Host "`nALL 6 REPORT ABLATION BATCHES COMPLETE!"
}
finally {
    Pop-Location
    if ($startedBlocks) {
        Stop-Process -Name "Blocks" -Force -ErrorAction SilentlyContinue
    }
}
