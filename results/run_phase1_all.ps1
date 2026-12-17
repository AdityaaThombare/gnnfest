$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$py = Join-Path $repoRoot ".venv\Scripts\python.exe"
$summary = Join-Path $repoRoot "results\phase1_summary.log"

$env:PYTHONUNBUFFERED = "1"
$jobs = @(
    @{ Name = "run_phase1_ablations.py"; ExtraArgs = @("--budget-hours", "3.0"); Log = "results\phase1_ablations.log" },
    @{ Name = "run_phase1_structures.py"; ExtraArgs = @(); Log = "results\phase1_structures.log" },
    @{ Name = "run_phase1_figures.py"; ExtraArgs = @(); Log = "results\phase1_figures.log" }
)

"=== PHASE 1 RUN STARTED $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $summary -Encoding utf8

foreach ($job in $jobs) {
    $scriptName = $job.Name
    $extra = $job.ExtraArgs
    $logPath = Join-Path $repoRoot $job.Log
    $tStart = Get-Date
    "[$($tStart.ToString('yyyy-MM-dd HH:mm:ss'))] START $scriptName -> $($job.Log)" | Out-File -FilePath $summary -Append -Encoding utf8

    & $py -u $scriptName @extra *> $logPath
    $code = $LASTEXITCODE

    $tEnd = Get-Date
    $dur = [math]::Round(($tEnd - $tStart).TotalSeconds, 1)
    "[$($tEnd.ToString('yyyy-MM-dd HH:mm:ss'))] END   $scriptName | exit_code=$code | duration_sec=$dur" | Out-File -FilePath $summary -Append -Encoding utf8
}

"=== PHASE 1 RUN FINISHED $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $summary -Append -Encoding utf8
