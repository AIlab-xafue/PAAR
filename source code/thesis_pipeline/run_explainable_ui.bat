@echo off
setlocal

set PYTHON_EXE=D:\project_gujia\.venv_thesis_pipeline\Scripts\python.exe
if not exist "%PYTHON_EXE%" (
  echo Python environment not found: %PYTHON_EXE%
  exit /b 1
)

"%PYTHON_EXE%" D:\project_gujia\code\thesis_pipeline\src\explainable_ui.py

