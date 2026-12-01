# Run once from the project folder (PowerShell):  Set-ExecutionPolicy -Scope Process Bypass; .\setup_windows.ps1
$ErrorActionPreference = "Stop"
setx PYTHONUTF8 1 | Out-Null; $env:PYTHONUTF8 = "1"
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }          # Python 3.12 worked best on your laptop
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # small CPU build (the app needs no GPU)
python -m pip install -r requirements.txt
python -m pytest -q tests
python tools\make_demo_video.py demo.mp4
Write-Host "`nDONE. Start the app with:  .\run_app.ps1   (use demo.mp4 to try it)"
