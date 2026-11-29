# Starts the core training queue (scripts\run_core_retry.ps1) with the environment used for all runs.
# Launched at Windows login by "nmslt_resume_training.cmd" in the Startup folder, so training continues
# by itself after a restart. When the core set is finished, the Startup entry is removed.
Set-Location E:\nmm-slt
$env:PATH = "E:\nmm-slt\.venv\Scripts;$env:PATH"
$env:TEMP = 'E:\nmm-slt\.pip-tmp'; $env:TMP = $env:TEMP
$env:OPENBLAS_NUM_THREADS = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:MPLBACKEND = 'Agg'; $env:PYTHONUNBUFFERED = '1'
$env:HF_HOME = 'E:\nmm-slt\.hf-cache'
$log = "E:\nmm-slt\.pip-tmp\core_runs_$(Get-Date -Format 'yyyyMMdd-HHmm').log"
powershell -ExecutionPolicy Bypass -File scripts\run_core_retry.ps1 *> $log
if ($LASTEXITCODE -eq 0) {
  Remove-Item "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\nmslt_resume_training.cmd" -ErrorAction SilentlyContinue
}
