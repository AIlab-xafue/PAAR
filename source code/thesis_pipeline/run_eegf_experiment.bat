@echo off
setlocal

set ROOT=D:\project_gujia
set SCRIPT_DIR=%~dp0
set PYTHON=%ROOT%\.venv_thesis_pipeline\Scripts\python.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set PRICE_PRED_DIR=%ROOT%\results\thesis_pipeline\b1
set OUTPUT_DIR=%ROOT%\results\thesis_pipeline\eegf

"%PYTHON%" "%SCRIPT_DIR%src\train_our_method_eegf.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%PRICE_PRED_DIR%" ^
  --text_model_name_or_path hfl/chinese-roberta-wwm-ext ^
  --output_dir "%OUTPUT_DIR%" ^
  --max_length 192 ^
  --num_train_epochs 2 ^
  --learning_rate 1e-5 ^
  --top_k_blocks 6

endlocal
