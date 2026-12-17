#requires -Version 5.1
<# Run stream_bench.py against an already-running Strata server with metrics sampling on the engine PID. #>
param(
    [Parameter(Mandatory = $true)][string]$SpecFile,
    [Parameter(Mandatory = $true)][string]$OutFile,
    [int]$EnginePid = 0,
    [string]$Csv = "C:\Project\Qwen\logs\strata-metrics.csv"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$Root = "C:\Project\Qwen"
if (-not $EnginePid) {
    $procs = Get-Process | Where-Object { $_.Path -like "*\Strata\components\*strata.exe" }
    if (-not $procs) { throw "Strata engine process not found" }
    $EnginePid = ($procs | Sort-Object WorkingSet64 -Descending | Select-Object -First 1).Id
}
Write-Host "[STRATA-BENCH] engine pid=$EnginePid"
$sampler = Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Root 'tests\metrics_sampler.ps1'), '-ServerPid', "$EnginePid", '-OutCsv', $Csv, '-DurationSec', '3600') -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 1
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$null = & python (Join-Path $Root 'tests\stream_bench.py') $SpecFile $OutFile 2>&1
$sw.Stop()
try { Stop-Process -Id $sampler.Id -Force -ErrorAction SilentlyContinue } catch {}
Start-Sleep -Milliseconds 800
$j = Get-Content -Raw -Encoding UTF8 $OutFile | ConvertFrom-Json
for ($i = 0; $i -lt $j.turns.Count; $i++) {
    $t = $j.turns[$i]
    $st = $t.server_timings
    Write-Host ("[STRATA-BENCH] turn{0}: first_token={1}s first_content={2}s end={3}s prompt_tok={4} completion={5} cache_n={6} prompt_n={7} prefill={8} decode={9} draft={10}/{11} head={12}" -f `
        ($i + 1), $t.first_token_s, $t.first_content_s, $t.end_s, $t.prompt_tokens, $t.completion_tokens, $st.cache_n, $st.prompt_n, $st.prompt_per_second, $st.predicted_per_second, $st.draft_n_accepted, $st.draft_n, $t.content_head)
}
if (Test-Path $Csv) {
    $rows = Import-Csv $Csv | Where-Object { $_.ded_mb }
    if ($rows) {
        Write-Host ("[STRATA-BENCH] peaks: vram_ded={0}MB shared={1}MB adapter={2}MB ws={3}MB avail_min={4}MB committed={5}MB pgin={6}" -f `
            [math]::Round((($rows | Measure-Object ded_mb -Maximum).Maximum)), [math]::Round((($rows | Measure-Object shm_mb -Maximum).Maximum)),
            [math]::Round((($rows | Measure-Object adapter_ded_mb -Maximum).Maximum)), [math]::Round((($rows | Measure-Object ws_mb -Maximum).Maximum)),
            [math]::Round((($rows | Measure-Object avail_mb -Minimum).Minimum)), [math]::Round((($rows | Measure-Object committed_mb -Maximum).Maximum)),
            [math]::Round((($rows | Measure-Object pages_in -Maximum).Maximum)))
    }
}
Write-Host ("[STRATA-BENCH] total_wall_s=" + [math]::Round($sw.Elapsed.TotalSeconds, 1))
