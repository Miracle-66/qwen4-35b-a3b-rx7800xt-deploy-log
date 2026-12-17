#requires -Version 5.1
<# Novel long-context acceptance: start 256K profile -> stream single long prompt -> metrics -> stop #>
param(
    [string]$SpecFile = "C:\Project\Qwen\logs\novel-spec-256k.json",
    [string]$OutFile  = "C:\Project\Qwen\tests\bench-results\q-novel-200k.json",
    [int]$Ctx = 262144, [int]$Ub = 1024, [int]$Ncmoe = 6, [string]$Kv = "q4_0", [int]$Port = 8080
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$Root = "C:\Project\Qwen"
$Bin = Join-Path $Root "bin\llama-server.exe"
$Model = Join-Path $Root "models\Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"
$stamp = Get-Date -Format "HHmmss"
$outLog = Join-Path $Root "logs\novel-$stamp.out.log"
$errLog = Join-Path $Root "logs\novel-$stamp.err.log"
$csv = Join-Path $Root "logs\novel-$stamp.csv"
& (Join-Path $Root "scripts\stop_server.ps1") -Port $Port | Out-Null
$argsList = @('-m', $Model, '-ngl', '99', '--load-mode', 'mmap', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU',
    '-c', "$Ctx", '-fa', 'on', '-ctk', $Kv, '-ctv', $Kv, '-ub', "$Ub", '-t', '6', '-np', '1', '--jinja',
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.0', '--presence-penalty', '0.0', '--reasoning', 'on',
    '--host', '127.0.0.1', '--port', "$Port")
if ($Ncmoe -gt 0) { $argsList += @('-ncmoe', "$Ncmoe") }
$t0 = Get-Date
$sp = Start-Process -FilePath $Bin -ArgumentList $argsList -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
$ready = $false
while (((Get-Date) - $t0).TotalSeconds -lt 600) {
    try { $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 -UseBasicParsing; if ($h.StatusCode -eq 200) { $ready = $true; break } } catch {}
    Start-Sleep -Seconds 2
}
Write-Host "[NOVEL] ready=$ready load=$([math]::Round(((Get-Date)-$t0).TotalSeconds,1))s"
if (-not $ready) { exit 1 }
$sampler = Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Root 'tests\metrics_sampler.ps1'), '-ServerPid', "$($sp.Id)", '-OutCsv', $csv, '-DurationSec', '3600') -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 1
$out = & python (Join-Path $Root 'tests\stream_bench.py') $SpecFile 2>&1 | Out-String
$out | Out-File -FilePath $OutFile -Encoding utf8
try { Stop-Process -Id $sampler.Id -Force -ErrorAction SilentlyContinue } catch {}
& (Join-Path $Root "scripts\stop_server.ps1") -Port $Port | Out-Null
$json = $out | ConvertFrom-Json
$t = $json.turns[0]
Write-Host ("[NOVEL] first_token=$($t.first_token_s)s first_content=$($t.first_content_s)s end=$($t.end_s)s prompt_tok=$($t.prompt_tokens) completion=$($t.completion_tokens) prefill=$($t.server_timings.prompt_per_second) decode=$($t.server_timings.predicted_per_second)")
Write-Host ("[NOVEL] ANSWER_HEAD: " + $t.content_head)
$rows = Import-Csv $csv | Where-Object { $_.ded_mb }
if ($rows) {
    Write-Host ("[NOVEL] PEAKS: vram_ded={0} shared={1} adapter={2} ws={3} avail_min={4} committed={5} pgin={6}" -f `
        [math]::Round((($rows | Measure-Object ded_mb -Maximum).Maximum)), [math]::Round((($rows | Measure-Object shm_mb -Maximum).Maximum)),
        [math]::Round((($rows | Measure-Object adapter_ded_mb -Maximum).Maximum)), [math]::Round((($rows | Measure-Object ws_mb -Maximum).Maximum)),
        [math]::Round((($rows | Measure-Object avail_mb -Minimum).Minimum)), [math]::Round((($rows | Measure-Object committed_mb -Maximum).Maximum)),
        [math]::Round((($rows | Measure-Object pages_in -Maximum).Maximum)))
}
