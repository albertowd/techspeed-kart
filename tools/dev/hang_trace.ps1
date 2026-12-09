# Windows' own trace of the last minutes, saved when a game gets stuck while the comparison videos are recorded.
#
# Run it in a PowerShell opened as an administrator (Windows Performance Recorder needs one), before recording, and
# leave it running:
#
#     powershell -ExecutionPolicy Bypass -File tools\dev\hang_trace.ps1
#
# It starts WPR in memory (GeneralProfile, GPU, Audio: every thread's waits, the graphics driver's and the audio's
# work; only the last minutes kept, nothing written until asked). When tools/video_watch.py finds a game stuck (exited
# but still listed: in 2026-12 that came before Windows froze), it makes build\video\watch\save_trace, and this saves
# the trace as build\video\watch\hang_<time>.etl (open it in Windows Performance Analyzer), then starts again.
# Ctrl+C stops it, saving nothing.
param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path)

$watch = Join-Path $Root "build\video\watch"
New-Item -ItemType Directory -Force $watch | Out-Null
$flag = Join-Path $watch "save_trace"
Remove-Item $flag -ErrorAction SilentlyContinue
$profiles = @("-start", "GeneralProfile", "-start", "GPU", "-start", "Audio")

function Start-Trace {
    & wpr.exe -cancel 2>$null | Out-Null
    & wpr.exe @profiles
    if ($LASTEXITCODE -ne 0) { throw "WPR didn't start (an administrator's PowerShell?)" }
    Write-Host (Get-Date -Format "HH:mm:ss") "tracing in memory; waiting for a stuck game ($flag)"
}

Start-Trace
try {
    while ($true) {
        if (Test-Path $flag) {
            $out = Join-Path $watch ("hang_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".etl")
            Write-Host (Get-Date -Format "HH:mm:ss") "a stuck game:" (Get-Content $flag) "- saving $out"
            & wpr.exe -stop $out
            Remove-Item $flag -ErrorAction SilentlyContinue
            Start-Trace
        }
        Start-Sleep -Seconds 1
    }
}
finally {
    & wpr.exe -cancel 2>$null | Out-Null
}
