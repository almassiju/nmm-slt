# Runs scripts\run_core.ps1 again after a crash (e.g. out of memory), up to 10 attempts.
# Finished runs are skipped and an unfinished run continues from its last saved epoch (--resume).
# Before each attempt it waits until at least 2 GB of memory (RAM + page file) is free: C5 ran at
# normal speed with 2-5 GB free, and crashed when it fell to about 1 GB.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_core_retry.ps1
function Free-CommitGB {
  $os = Get-CimInstance Win32_OperatingSystem
  return [math]::Round($os.FreeVirtualMemory / 1MB, 1)
}
for ($i = 1; $i -le 10; $i++) {
  $waited = 0
  while ((Free-CommitGB) -lt 2) {
    if ($waited % 10 -eq 0) {
      Write-Host "$(Get-Date -Format 'HH:mm') waiting: only $(Free-CommitGB) GB memory free (need 2). Close browsers/apps."
    }
    Start-Sleep -Seconds 60
    $waited++
  }
  Write-Host "=== attempt $i ($(Get-Date -Format 'yyyy-MM-dd HH:mm'), $(Free-CommitGB) GB free) ==="
  powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\run_core.ps1"
  if ($LASTEXITCODE -eq 0) { Write-Host "CORE SET DONE"; exit 0 }
  Write-Host "attempt $i failed; retrying in 3 minutes"
  Start-Sleep -Seconds 180
}
exit 1
