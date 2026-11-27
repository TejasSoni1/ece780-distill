# Capture a window by process name / title to PNG (used for the write-up figures).
#   pwsh demo\screenshot.ps1 -Process Blocks -Out figs\airsim_gui.png
#   pwsh demo\screenshot.ps1 -Title "ECE780 policy view" -Out figs\airsim_policy_view.png
param([string]$Process = "", [string]$Title = "", [Parameter(Mandatory = $true)][string]$Out)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public class W32 {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern IntPtr FindWindow(string c, string t);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[W32]::SetProcessDPIAware() | Out-Null
if ($Title) { $h = [W32]::FindWindow($null, $Title) } else { $h = (Get-Process $Process | Where-Object MainWindowHandle -ne 0 | Select-Object -First 1).MainWindowHandle }
if (-not $h -or $h -eq [IntPtr]::Zero) { throw "window not found" }
[W32]::SetForegroundWindow($h) | Out-Null
Start-Sleep -Milliseconds 400
$r = New-Object W32+RECT
[W32]::GetWindowRect($h, [ref]$r) | Out-Null
$w = $r.R - $r.L; $hgt = $r.B - $r.T
$bmp = New-Object System.Drawing.Bitmap $w, $hgt
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size)
$bmp.Save((Join-Path (Get-Location) $Out), [System.Drawing.Imaging.ImageFormat]::Png)
"saved $Out ($w x $hgt)"
