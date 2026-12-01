Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py --server.address 0.0.0.0
