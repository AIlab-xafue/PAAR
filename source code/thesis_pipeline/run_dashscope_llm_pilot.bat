@echo off
setlocal

set ROOT=D:\project_gujia
set PYTHONPATH=%ROOT%\.venv_thesis_pipeline\Lib\site-packages
set PYTHON_EXE=C:\WINDOWS\py.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set RESULT_ROOT=%ROOT%\results\thesis_pipeline
set SRC_DIR=%ROOT%\code\thesis_pipeline\src

if "%DASHSCOPE_API_KEY%"=="" (
  echo DASHSCOPE_API_KEY is not set.
  exit /b 1
)

%PYTHON_EXE% -3.10 "%SRC_DIR%\train_llm_zero_shot.py" ^
  --provider dashscope ^
  --data_path "%DATA_PATH%" ^
  --output_dir "%RESULT_ROOT%\a9_llm_zero_shot_pilot_qwenflash_30" ^
  --model qwen-flash ^
  --max_chars 1000 ^
  --max_samples_per_split 30 ^
  --keep_no_text_uniform ^
  --request_timeout 45

%PYTHON_EXE% -3.10 "%SRC_DIR%\train_c1_late_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --text_pred_dir "%RESULT_ROOT%\a9_llm_zero_shot_pilot_qwenflash_30" ^
  --output_dir "%RESULT_ROOT%\c1_b8_llm_zero_shot_pilot_qwenflash_30"

%PYTHON_EXE% -3.10 "%SRC_DIR%\train_llm_zero_shot.py" ^
  --provider dashscope ^
  --data_path "%DATA_PATH%" ^
  --output_dir "%RESULT_ROOT%\a10_llm_zero_shot_pilot_qwenplus_30" ^
  --model qwen-plus ^
  --max_chars 1000 ^
  --max_samples_per_split 30 ^
  --keep_no_text_uniform ^
  --request_timeout 60

%PYTHON_EXE% -3.10 "%SRC_DIR%\train_c1_late_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --text_pred_dir "%RESULT_ROOT%\a10_llm_zero_shot_pilot_qwenplus_30" ^
  --output_dir "%RESULT_ROOT%\c1_b8_llm_zero_shot_pilot_qwenplus_30"

endlocal
