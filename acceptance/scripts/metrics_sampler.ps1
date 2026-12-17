#requires -Version 5.1
param(
    [Parameter(Mandatory = $true)][int]$ServerPid,
    [Parameter(Mandatory = $true)][string]$OutCsv,
    [int]$DurationSec = 3600
)
# Samples GPU process memory (dedicated/shared), adapter dedicated memory, process working set,
# system available memory / committed bytes / page reads (hard faults) once per ~1.5s.
$ErrorActionPreference = "SilentlyContinue"
$deadline = (Get-Date).AddSeconds($DurationSec)
"ts,ded_mb,shm_mb,adapter_ded_mb,ws_mb,avail_mb,committed_mb,pages_in" | Out-File -FilePath $OutCsv -Encoding ascii

function Sum-GpuCounter([string]$path, [int]$procId) {
    $sum = 0.0
    try {
        $c = Get-Counter -Counter $path -MaxSamples 1
        foreach ($s in $c.CounterSamples) {
            if ($s.InstanceName -like "pid_$($procId)_*") { $sum += $s.CookedValue }
        }
    } catch {}
    return $sum / 1MB
}
function Get-GpuCounterValues([string]$path) {
    $vals = @()
    try {
        $c = Get-Counter -Counter $path -MaxSamples 1
        foreach ($s in $c.CounterSamples) {
            if ($s.CookedValue -gt 0) { $vals += ($s.CookedValue / 1MB) }
        }
    } catch {}
    return $vals
}

while ((Get-Date) -lt $deadline) {
    $p = Get-Process -Id $ServerPid
    if (-not $p) { break }
    $ded = Sum-GpuCounter '\GPU Process Memory(*)\Dedicated Usage' $ServerPid
    $shm = Sum-GpuCounter '\GPU Process Memory(*)\Shared Usage' $ServerPid
    $adapter = 0.0
    foreach ($v in (Get-GpuCounterValues '\GPU Adapter Memory(*)\Dedicated Usage')) { $adapter += $v }
    $ws = $p.WorkingSet64 / 1MB
    $avail = 0.0; $committed = 0.0; $pgin = 0.0
    try {
        $m = Get-Counter -Counter '\Memory\Available MBytes', '\Memory\Committed Bytes', '\Memory\Pages Input/sec' -MaxSamples 1
        foreach ($s in $m.CounterSamples) {
            switch -Wildcard ($s.Path) {
                '*available mbytes*'  { $avail = $s.CookedValue }
                '*committed bytes*'   { $committed = $s.CookedValue / 1MB }
                '*pages input/sec*'   { $pgin = $s.CookedValue }
            }
        }
    } catch {}
    $line = "{0},{1:F1},{2:F1},{3:F1},{4:F1},{5:F1},{6:F1},{7:F1}" -f (Get-Date -Format "HH:mm:ss"), $ded, $shm, $adapter, $ws, $avail, $committed, $pgin
    $line | Out-File -FilePath $OutCsv -Append -Encoding ascii
    Start-Sleep -Milliseconds 500
}
