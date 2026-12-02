# Phase 00 read-only evidence capture.
# Re-run from the project root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\phase00_capture.ps1
# Machine-specific inputs: $ProbePython (supporting probe only) and the project venv below.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'artifacts\phase00'
$projectPy = Join-Path $root 'LedgerLens\Scripts\python.exe'
$ProbePython = Join-Path $env:USERPROFILE 'miniforge3\python.exe'
$probeScript = Join-Path $PSScriptRoot 'phase00_probe_bf16.py'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$stamp = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK')

function Save-Evidence([string]$name, [string]$body) {
    Set-Content -Path (Join-Path $out $name) -Value ("captured=" + $stamp + "`r`n" + $body) -Encoding utf8
}

# 1. Driver and GPU (driver-reported CUDA)
$smi = (& nvidia-smi 2>&1 | Out-String)
Save-Evidence 'nvidia-smi-full.txt' $smi
$smiq = (& nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit,power.draw,temperature.gpu --format=csv 2>&1 | Out-String)
Save-Evidence 'nvidia-smi-query.csv' $smiq

# 2. Read-only BF16 probe with a separate torch install (nightly; supporting evidence only)
$probe = (& $ProbePython -I $probeScript 2>&1 | Out-String)
Save-Evidence 'probe-miniforge-nightly-torch-bf16.txt' ("exit_probe_note=supporting only; not the project venv`r`n" + $probe)

# 3. Project venv state (pip only, before the phase 00 install)
$venvList = (& $projectPy -m pip list 2>&1 | Out-String)
Save-Evidence 'project-venv-pip-list.txt' $venvList

# 4. Folder collision check (venv folder vs ledgerlens package name)
$coll = "ledgerlens_path_exists=" + (Test-Path (Join-Path $root 'ledgerlens')) + "`r`nvenv_cfg_via_lowercase_path=" + (Test-Path (Join-Path $root 'ledgerlens\pyvenv.cfg')) + "`r`nvenv_cfg_via_venv_path=" + (Test-Path (Join-Path $root 'LedgerLens\pyvenv.cfg'))
Save-Evidence 'folder-collision-check.txt' $coll

# 5. Storage and memory
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$disk = Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Name -in @('C', 'E') } | ForEach-Object { $_.Name + ' free_GB=' + [math]::Round($_.Free / 1GB, 1) }
Save-Evidence 'host-memory-storage.txt' ("ram_total_GB=" + $ram + "`r`n" + (Get-CimInstance Win32_Processor).Name + "`r`n" + ($disk -join "`r`n"))

# 6. WSL and prerequisites (read-only sweep)
$wsl = (wsl -l -v 2>$null) -replace "`0", ''
Save-Evidence 'wsl-distros.txt' ($wsl -join "`r`n")
$tools = foreach ($c in @('git', 'node', 'npm', 'docker', 'psql', 'uv', 'pdftoppm', 'tesseract')) {
    $cmd = Get-Command $c -ErrorAction SilentlyContinue
    if ($cmd) { $c + ' -> ' + $cmd.Source } else { $c + ' -> not on PATH' }
}
$versions = @((& git --version 2>$null), (& node --version 2>$null), (& $projectPy --version 2>&1)) -join '; '
Save-Evidence 'prerequisite-sweep.txt' (($tools -join "`r`n") + "`r`nversions: " + $versions + "`r`nGit repository at project root: " + (Test-Path (Join-Path $root '.git')))

# 7. Hugging Face candidate metadata (licence tag, gating, repo files, byte sizes)
$hf = foreach ($m in @('Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-4B', 'Qwen/Qwen3-VL-2B-Instruct', 'Qwen/Qwen3-VL-4B-Instruct', 'Qwen/Qwen3-VL-8B-Instruct')) {
    try {
        $r = Invoke-RestMethod -Uri ('https://huggingface.co/api/models/' + $m + '?blobs=true') -TimeoutSec 60
        $total = 0.0; $st = 0.0; $py = @()
        foreach ($s in $r.siblings) { if ($s.size) { $total += [double]$s.size }; if ($s.rfilename -like '*.safetensors') { $st += [double]$s.size }; if ($s.rfilename -like '*.py') { $py += $s.rfilename } }
        [pscustomobject]@{
            id = $m; pipeline = $r.pipeline_tag; licence_tags = (($r.tags | Where-Object { $_ -like 'license:*' }) -join ','); gated = $r.gated
            architectures = (($r.config.architectures) -join ';'); safetensors_bytes = [long]$st; repo_total_bytes = [long]$total
            python_files = ($py -join ','); files = $r.siblings.Count
        }
    } catch { [pscustomobject]@{ id = $m; error = $_.Exception.Message } }
}
Save-Evidence 'hf-candidate-metadata.json' (($hf | ConvertTo-Json -Depth 4))

# 8. Dataset records (Zenodo) for FATURA
$zen = foreach ($id in @('10371464', '8261508')) {
    $z = Invoke-RestMethod -Uri ('https://zenodo.org/api/records/' + $id) -TimeoutSec 60
    [pscustomobject]@{
        record = $id; title = $z.metadata.title; licence = $z.metadata.license.id; doi = $z.doi
        says_generated_from_50_templates = ($z.metadata.description -match '50 different templates')
        files = @($z.files | ForEach-Object { [pscustomobject]@{ key = $_.key; bytes = [long]$_.size } })
    }
}
Save-Evidence 'zenodo-fatura-records.json' (($zen | ConvertTo-Json -Depth 5))

# 9. Candidate package versions and Windows wheel availability (PyPI)
$pypi = foreach ($pkg in @('bitsandbytes', 'transformers', 'peft', 'accelerate', 'pytest', 'hypothesis')) {
    $r = Invoke-RestMethod -Uri ('https://pypi.org/pypi/' + $pkg + '/json') -TimeoutSec 60
    $v = $r.info.version
    $wins = @($r.releases.$v | Where-Object { $_.filename -like '*win_amd64*' -or $_.filename -like '*py3-none-any*' } | ForEach-Object { $_.filename + ' bytes=' + $_.size })
    [pscustomobject]@{ package = $pkg; latest = $v; requires_python = $r.info.requires_python; wheels = ($wins -join ' | ') }
}
Save-Evidence 'pypi-candidate-versions.json' (($pypi | ConvertTo-Json -Depth 4))

Write-Output ("capture_done " + $stamp)
