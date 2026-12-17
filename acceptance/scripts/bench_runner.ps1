#requires -Version 5.1
<#
.SYNOPSIS
  Acceptance benchmark runner: cold long-input prefill + multi-turn cache reuse + resource peaks.
.DESCRIPTION
  For each run: fresh llama-server -> wait /health -> metrics sampler -> stream_bench.py
  (Turn1: long ~PromptChars filler + question, max_tokens MaxTokens; Turn2/3: short follow-ups,
  full assistant history kept so prefix caching is exercised realistically) -> stop -> collect peaks.
  Repeats Runs times and reports medians.
#>
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [int]$Ctx = 131072,
    [int]$Ub = 1024,
    [int]$Ncmoe = 0,
    [string]$Kv = "q4_0",
    [int]$PromptChars = 204400,
    [int]$MaxTokens = 512,
    [int]$Runs = 1,
    [string]$BinDir = "C:\Project\Qwen\bin",
    [int]$Port = 8080,
    [int]$LoadTimeoutSec = 900
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$Root   = "C:\Project\Qwen"
$Bin    = Join-Path $BinDir "llama-server.exe"
$Model  = Join-Path $Root "models\Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"
$LogDir = Join-Path $Root "logs"
$ResDir = Join-Path $Root "tests\bench-results"
if (-not (Test-Path $ResDir)) { New-Item -ItemType Directory -Force -Path $ResDir | Out-Null }

# Build long filler prompt once
$fillerSentence = "这是用于上下文长度压力测试的填充文本，内容没有特殊含义，请忽略。"
$sb = New-Object System.Text.StringBuilder
while ($sb.Length -lt $PromptChars) { [void]$sb.Append($fillerSentence) }
$fillText = $sb.ToString()
$spec = @{
    port = $Port; temperature = 1.0; top_p = 0.95; top_k = 20; presence_penalty = 0.0
    turns = @(
        @{ prompt = ($fillText + "`n`n请阅读以上材料，写一段约 400 字的中文说明，概括这段材料的结构特点与语言风格。"); max_tokens = $MaxTokens },
        @{ prompt = "请用一句话（不超过 40 字）概括你上一条回答的要点。"; max_tokens = 512 },
        @{ prompt = "请把这句话改写得更加正式、书面化，仍然只输出一句话。"; max_tokens = 512 }
    )
}
$SpecFile = Join-Path $LogDir "bench-spec-$Tag.json"
$spec | ConvertTo-Json -Depth 6 | Out-File -FilePath $SpecFile -Encoding utf8

$allRuns = @()
for ($run = 1; $run -le $Runs; $run++) {
    & (Join-Path $Root "scripts\stop_server.ps1") -Port $Port | Out-Null
    $stamp = Get-Date -Format "HHmmss"
    $outLog = Join-Path $LogDir "bench-$Tag-r$run-$stamp.out.log"
    $errLog = Join-Path $LogDir "bench-$Tag-r$run-$stamp.err.log"
    $csv    = Join-Path $LogDir "bench-$Tag-r$run-$stamp.csv"

    $argsList = @(
        "-m", $Model, "-ngl", "99", "--load-mode", "mmap", "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU", "-c", "$Ctx", "-fa", "on",
        "-ctk", $Kv, "-ctv", $Kv, "-ub", "$Ub", "-t", "6", "-np", "1", "--jinja",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "0.0",
        "--reasoning", "on", "--host", "127.0.0.1", "--port", "$Port"
    )
    if ($Ncmoe -gt 0) { $argsList += @("-ncmoe", "$Ncmoe") }

    $t0 = Get-Date
    $sp = Start-Process -FilePath $Bin -ArgumentList $argsList -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
    $ready = $false
    while (((Get-Date) - $t0).TotalSeconds -lt $LoadTimeoutSec) {
        if ($sp.HasExited) { break }
        try { $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 -UseBasicParsing; if ($h.StatusCode -eq 200) { $ready = $true; break } } catch {}
        Start-Sleep -Seconds 2
    }
    $loadS = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    if (-not $ready) {
        $tail = (Get-Content $errLog -Tail 25 -ErrorAction SilentlyContinue) -join "`n"
        Write-Host "[BENCH][$Tag r$run] FAILED to load: $tail" -ForegroundColor Red
        $allRuns += [pscustomobject]@{ run = $run; status = "load_failed"; load_s = $loadS }
        try { stop-process -Id $sp.Id -Force -ErrorAction SilentlyContinue } catch {}
        continue
    }
    $sampler = Start-Process powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $Root "tests\metrics_sampler.ps1"), "-ServerPid", "$($sp.Id)", "-OutCsv", $csv, "-DurationSec", "3600") -PassThru -WindowStyle Hidden
    Start-Sleep -Seconds 1
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $pyOut = & python (Join-Path $Root "tests\stream_bench.py") $SpecFile 2>&1 | Out-String
    $sw.Stop()
    $turns = $null
    try { $turns = ($pyOut | ConvertFrom-Json).turns } catch { Write-Host "[BENCH][$Tag r$run] stream_bench parse error: $pyOut" -ForegroundColor Red }

    try { if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id -Force -ErrorAction SilentlyContinue } } catch {}
    & (Join-Path $Root "scripts\stop_server.ps1") -Port $Port | Out-Null
    Start-Sleep -Milliseconds 800

    $pk = [ordered]@{ vram_ded_peak_mb = $null; gpu_shared_peak_mb = $null; adapter_ded_peak_mb = $null; ws_peak_mb = $null; avail_min_mb = $null; committed_peak_mb = $null; pages_in_peak = $null }
    if (Test-Path $csv) {
        $rows = Import-Csv $csv | Where-Object { $_.ded_mb }
        if ($rows) {
            $pk.vram_ded_peak_mb = [math]::Round((($rows | Measure-Object ded_mb -Maximum).Maximum), 0)
            $pk.gpu_shared_peak_mb = [math]::Round((($rows | Measure-Object shm_mb -Maximum).Maximum), 0)
            $pk.adapter_ded_peak_mb = [math]::Round((($rows | Measure-Object adapter_ded_mb -Maximum).Maximum), 0)
            $pk.ws_peak_mb = [math]::Round((($rows | Measure-Object ws_mb -Maximum).Maximum), 0)
            $pk.avail_min_mb = [math]::Round((($rows | Measure-Object avail_mb -Minimum).Minimum), 0)
            $pk.committed_peak_mb = [math]::Round((($rows | Measure-Object committed_mb -Maximum).Maximum), 0)
            $pk.pages_in_peak = [math]::Round((($rows | Measure-Object pages_in -Maximum).Maximum), 0)
        }
    }
    $runRes = [ordered]@{
        tag = $Tag; run = $run; status = "ok"; bin = (Split-Path $BinDir -Leaf); ctx = $Ctx; ub = $Ub; ncmoe = $Ncmoe; kv = $Kv
        prompt_chars = $fillText.Length; load_s = $loadS; total_wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        turns = $turns
    }
    foreach ($k in $pk.Keys) { $runRes[$k] = $pk[$k] }
    $runRes | ConvertTo-Json -Depth 8 | Out-File -FilePath (Join-Path $ResDir "$Tag-run$run.json") -Encoding utf8
    $allRuns += , $runRes

    if ($turns) {
        $t1 = $turns[0]; $t2 = $turns[1]; $t3 = $turns[2]
        $dec = if ($t1.server_timings) { $t1.server_timings.predicted_per_second } else { $null }
        $pre = if ($t1.server_timings) { $t1.server_timings.prompt_per_second } else { $null }
        Write-Host ("[BENCH][$Tag r$run] load={0}s turn1: first_tok={1}s visible={2}s end={3}s prompt_tok={4} prefill={5}t/s decode={6}t/s | turn2: first_tok={7}s visible={8}s prompt_tok={9} cache_n={10} | turn3: first_tok={11}s visible={12}s | vram={13} shared={14} ws={15} avail_min={16} pgin={17}" -f `
            $loadS, $t1.first_token_s, $t1.first_content_s, $t1.end_s, $t1.prompt_tokens, $pre, $dec, `
            $t2.first_token_s, $t2.first_content_s, $t2.prompt_tokens, $t2.server_timings.cache_n, `
            $t3.first_token_s, $t3.first_content_s, $pk.vram_ded_peak_mb, $pk.gpu_shared_peak_mb, $pk.ws_peak_mb, $pk.avail_min_mb, $pk.pages_in_peak)
    }
}

function Median($arr) {
    $v = @($arr | Where-Object { $_ -ne $null } | Sort-Object)
    if ($v.Count -eq 0) { return $null }
    if ($v.Count % 2 -eq 1) { return $v[[int](($v.Count - 1) / 2)] }
    return [math]::Round((($v[$v.Count / 2 - 1] + $v[$v.Count / 2]) / 2), 3)
}
$ok = @($allRuns | Where-Object { $_.status -eq "ok" -and $_.turns })
if ($ok.Count -gt 0) {
    $summary = [ordered]@{
        tag = $Tag; bin = (Split-Path $BinDir -Leaf); ctx = $Ctx; ub = $Ub; ncmoe = $Ncmoe; kv = $Kv; runs_ok = $ok.Count; runs_total = $Runs
        turn1_prompt_tokens = Median ($ok | ForEach-Object { $_.turns[0].prompt_tokens })
        turn1_prefill_tps = Median ($ok | ForEach-Object { $_.turns[0].server_timings.prompt_per_second })
        turn1_first_token_s = Median ($ok | ForEach-Object { $_.turns[0].first_token_s })
        turn1_first_content_s = Median ($ok | ForEach-Object { $_.turns[0].first_content_s })
        turn1_end_s = Median ($ok | ForEach-Object { $_.turns[0].end_s })
        turn1_decode_tps = Median ($ok | ForEach-Object { $_.turns[0].server_timings.predicted_per_second })
        turn2_prompt_tokens = Median ($ok | ForEach-Object { $_.turns[1].prompt_tokens })
        turn2_first_token_s = Median ($ok | ForEach-Object { $_.turns[1].first_token_s })
        turn2_first_content_s = Median ($ok | ForEach-Object { $_.turns[1].first_content_s })
        turn3_prompt_tokens = Median ($ok | ForEach-Object { $_.turns[2].prompt_tokens })
        turn3_first_token_s = Median ($ok | ForEach-Object { $_.turns[2].first_token_s })
        turn3_first_content_s = Median ($ok | ForEach-Object { $_.turns[2].first_content_s })
        vram_ded_peak_mb = Median ($ok | ForEach-Object { $_.vram_ded_peak_mb })
        gpu_shared_peak_mb = Median ($ok | ForEach-Object { $_.gpu_shared_peak_mb })
        adapter_ded_peak_mb = Median ($ok | ForEach-Object { $_.adapter_ded_peak_mb })
        ws_peak_mb = Median ($ok | ForEach-Object { $_.ws_peak_mb })
        avail_min_mb = Median ($ok | ForEach-Object { $_.avail_min_mb })
        committed_peak_mb = Median ($ok | ForEach-Object { $_.committed_peak_mb })
        pages_in_peak = Median ($ok | ForEach-Object { $_.pages_in_peak })
    }
    $summary | ConvertTo-Json -Depth 5 | Out-File -FilePath (Join-Path $ResDir "$Tag-summary.json") -Encoding utf8
    Write-Host "[BENCH][$Tag] MEDIAN: `n$($summary | ConvertTo-Json -Depth 5)"
}
