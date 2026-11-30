@echo off
setlocal

set ROOT=D:\project_gujia
set SCRIPT_DIR=%~dp0
set PYTHON=%ROOT%\.venv_thesis_pipeline\Scripts\python.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set PRICE_PRED_DIR=%ROOT%\results\thesis_pipeline\b3_lstm
set HEAD_PRED_DIR=%ROOT%\results\thesis_pipeline\a6_headtail
set EVID_PRED_DIR=%ROOT%\results\thesis_pipeline\a6_evidence
set OUTPUT_DIR=%ROOT%\results\thesis_pipeline\safe_meta_ensemble_b3_lstm

"%PYTHON%" "%SCRIPT_DIR%src\train_safe_meta_ensemble.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%PRICE_PRED_DIR%" ^
  --head_pred_dir "%HEAD_PRED_DIR%" ^
  --evid_pred_dir "%EVID_PRED_DIR%" ^
  --output_dir "%OUTPUT_DIR%"

endlocal
