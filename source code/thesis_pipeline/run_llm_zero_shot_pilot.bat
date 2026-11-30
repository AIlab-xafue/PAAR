@echo off
setlocal

set ROOT=D:\project_gujia
set PYTHON=%ROOT%\.venv_thesis_pipeline\Scripts\python.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set RESULT_ROOT=%ROOT%\results\thesis_pipeline
set SRC_DIR=%ROOT%\code\thesis_pipeline\src

if "%OPENAI_API_KEY%"=="" (
  echo OPENAI_API_KEY is not set.
  exit /b 1
)

"%PYTHON%" "%SRC_DIR%\train_llm_zero_shot.py" ^
  --data_path "%DATA_PATH%" ^
  --output_dir "%RESULT_ROOT%\a9_llm_zero_shot_pilot_gpt5mini" ^
  --model gpt-5-mini ^
  --max_chars 1200 ^
  --max_samples_per_split 120 ^
  --keep_no_text_uniform

"%PYTHON%" "%SRC_DIR%\train_c1_late_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --text_pred_dir "%RESULT_ROOT%\a9_llm_zero_shot_pilot_gpt5mini" ^
  --output_dir "%RESULT_ROOT%\c1_b8_llm_zero_shot_pilot_gpt5mini"

endlocal
