@echo off
setlocal

set ROOT=D:\project_gujia
set SCRIPT_DIR=%~dp0
set PYTHON=%ROOT%\.venv_thesis_pipeline\Scripts\python.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set PRICE_PRED_DIR=%ROOT%\results\thesis_pipeline\b1
set TEXT_PRED_DIR=%ROOT%\results\thesis_pipeline\a6_headtail
set OUTPUT_DIR=%ROOT%\results\thesis_pipeline\ablation_headtail_no_uncertainty

"%PYTHON%" "%SCRIPT_DIR%src\train_dynamic_gated_fusion_v2.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%PRICE_PRED_DIR%" ^
  --text_pred_dir "%TEXT_PRED_DIR%" ^
  --output_dir "%OUTPUT_DIR%" ^
  --seed 42 ^
  --feature_mode no_uncertainty ^
  --scale_min 0.0 ^
  --scale_max 3.0 ^
  --scale_step 0.1

endlocal
