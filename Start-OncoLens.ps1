$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
if (Test-Path '.venv\Scripts\python.exe') {
    $python = '.venv\Scripts\python.exe'
} elseif ((Test-Path "$HOME\anaconda3\python.exe") -and
          ((Test-Path '.deps\psycopg2\__init__.py' -ErrorAction SilentlyContinue) -or
           (Test-Path 'vendor\psycopg2\__init__.py' -ErrorAction SilentlyContinue))) {
    $env:PYTHONPATH = "$PSScriptRoot\.deps;$PSScriptRoot\vendor"
    $python = "$HOME\anaconda3\python.exe"
} else {
    throw 'Install requirements into .venv first. See README.md.'
}
if (!(Test-Path 'dist\index.html')) { throw 'Run npm.cmd run build first.' }
& $python -m uvicorn api:app --host 127.0.0.1 --port 8000
