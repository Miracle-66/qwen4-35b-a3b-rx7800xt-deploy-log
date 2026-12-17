#requires -Version 5.1
<# Quality check: repo bug-fix task on the 128K default profile (non-stream answer saved to JSON) #>
param([int]$MaxTokens = 1024)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = "C:\Project\Qwen"
$Bin = Join-Path $Root "bin\llama-server.exe"
$Model = Join-Path $Root "models\Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"
& (Join-Path $Root "scripts\stop_server.ps1") -Port 8080 | Out-Null
$argsList = @('-m', $Model, '-ngl', '99', '--load-mode', 'mmap', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU',
    '-c', '131072', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-ub', '1024', '-t', '6', '-np', '1', '--jinja',
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.0', '--presence-penalty', '0.0', '--reasoning', 'on',
    '--host', '127.0.0.1', '--port', '8080')
$stamp = Get-Date -Format "HHmmss"
$sp = Start-Process -FilePath $Bin -ArgumentList $argsList -RedirectStandardOutput "$Root\logs\codeq-$stamp.out.log" -RedirectStandardError "$Root\logs\codeq-$stamp.err.log" -PassThru -WindowStyle Hidden
$ready = $false; $t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt 300) { try { $h = Invoke-WebRequest 'http://127.0.0.1:8080/health' -TimeoutSec 3 -UseBasicParsing; if ($h.StatusCode -eq 200) { $ready = $true; break } } catch {}; Start-Sleep 2 }
Write-Host "[CODEQ] ready=$ready"
$calc = @"
def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid
        else:
            hi = mid
    return lo if arr and arr[lo] == target else -1
"@
$test = @"
from calc import binary_search
assert binary_search([1, 3, 5, 7], 7) == 3
assert binary_search([1, 3, 5, 7], 1) == 0
assert binary_search([1, 3, 5, 7], 4) == -1
print("OK")
"@
$prompt = @"
下面是一个 Python 仓库里的 calc.py 和会失败的 test_calc.py。请找出 bug 并修复，只输出修复后的 calc.py 完整代码（不要解释，不要输出测试文件）。

calc.py:
~~~python
$calc
~~~

test_calc.py:
~~~python
$test
~~~
"@
$body = @{ model = 'qwen4'; messages = @(@{ role = 'user'; content = $prompt }); max_tokens = $MaxTokens; stream = $false } | ConvertTo-Json -Depth 6 -Compress
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$r = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 600
$sw.Stop()
$reasonHead = ""
if ($r.choices[0].message.reasoning_content) { $reasonHead = $r.choices[0].message.reasoning_content.Substring(0, [Math]::Min(400, $r.choices[0].message.reasoning_content.Length)) }
$res = [ordered]@{
    prompt = $prompt; reasoning_head = $reasonHead
    content = $r.choices[0].message.content; wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1); timings = $r.timings
}
$res | ConvertTo-Json -Depth 6 | Out-File -FilePath (Join-Path $Root 'tests\bench-results\q-code-bugfix.json') -Encoding utf8
$decTps = [math]::Round($r.timings.predicted_per_second, 1)
Write-Host ('[CODEQ] wall=' + $res.wall_s + 's decode=' + $decTps + ' t/s')
$hasFix = [bool]($res.content -match 'lo\s*=\s*mid\s*\+\s*1')
Write-Host ('[CODEQ] content_has_fix=' + $hasFix)
$headLen = [Math]::Min(160, $res.content.Length)
Write-Host ('[CODEQ] content_head: ' + $res.content.Substring(0, $headLen).Replace("`n", " "))
& (Join-Path $Root "scripts\stop_server.ps1") -Port 8080 | Out-Null
