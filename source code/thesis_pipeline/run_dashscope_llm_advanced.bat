@echo off
setlocal

set ROOT=D:\project_gujia
set PYTHON_EXE=%ROOT%\.venv_thesis_pipeline\Scripts\python.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set RESULT_ROOT=%ROOT%\results\thesis_pipeline
set SRC_DIR=%ROOT%\code\thesis_pipeline\src

if "%DASHSCOPE_API_KEY%"=="" (
  echo DASHSCOPE_API_KEY is not set.
  exit /b 1
)

%PYTHON_EXE% "%SRC_DIR%\train_llm_zero_shot.py" ^
  --provider dashscope ^
  --data_path "%DATA_PATH%" ^
  --output_dir "%RESULT_ROOT%\a11_llm_zero_shot_qwenplus_100" ^
  --model qwen-plus ^
  --max_chars 1000 ^
  --max_samples_per_split 100 ^
  --keep_no_text_uniform ^
  --request_timeout 60

%PYTHON_EXE% "%SRC_DIR%\train_c1_late_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --text_pred_dir "%RESULT_ROOT%\a11_llm_zero_shot_qwenplus_100" ^
  --output_dir "%RESULT_ROOT%\c1_b8_llm_zero_shot_qwenplus_100"

%PYTHON_EXE% "%SRC_DIR%\train_llm_conditional_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --llm_run_dir "%RESULT_ROOT%\a11_llm_zero_shot_qwenplus_100" ^
  --output_dir "%RESULT_ROOT%\c2_b8_llm_conditional_qwenplus_100"

%PYTHON_EXE% "%SRC_DIR%\train_llm_zero_shot.py" ^
  --provider dashscope ^
  --prompt_variant event_aware ^
  --data_path "%DATA_PATH%" ^
  --output_dir "%RESULT_ROOT%\a12_llm_zero_shot_qwenplus_100_eventaware" ^
  --model qwen-plus ^
  --max_chars 1000 ^
  --max_samples_per_split 100 ^
  --keep_no_text_uniform ^
  --request_timeout 60

%PYTHON_EXE% "%SRC_DIR%\train_c1_late_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --text_pred_dir "%RESULT_ROOT%\a12_llm_zero_shot_qwenplus_100_eventaware" ^
  --output_dir "%RESULT_ROOT%\c1_b8_llm_zero_shot_qwenplus_100_eventaware"

%PYTHON_EXE% "%SRC_DIR%\train_llm_conditional_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" ^
  --llm_run_dir "%RESULT_ROOT%\a12_llm_zero_shot_qwenplus_100_eventaware" ^
  --output_dir "%RESULT_ROOT%\c2_b8_llm_conditional_qwenplus_100_eventaware"

%PYTHON_EXE% "%SRC_DIR%\train_llm_price_refiner.py" ^
  --provider dashscope ^
  --data_path "%DATA_PATH%" ^
  --base_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --output_dir "%RESULT_ROOT%\a14_llm_price_refiner_qwenplus_100" ^
  --model qwen-plus ^
  --max_chars 800 ^
  --max_samples_per_split 100 ^
  --request_timeout 60

%PYTHON_EXE% "%SRC_DIR%\train_llm_refiner_fusion.py" ^
  --base_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --llm_run_dir "%RESULT_ROOT%\a14_llm_price_refiner_qwenplus_100" ^
  --output_dir "%RESULT_ROOT%\c3_b14_llm_price_refiner_qwenplus_100_advgrid"

%PYTHON_EXE% "%SRC_DIR%\train_c1_late_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --text_pred_dir "%RESULT_ROOT%\a12_llm_zero_shot_qwenplus_100_eventaware" ^
  --output_dir "%RESULT_ROOT%\c1_b14_llm_zero_shot_qwenplus_100_eventaware"

%PYTHON_EXE% "%SRC_DIR%\train_llm_conditional_fusion.py" ^
  --data_path "%DATA_PATH%" ^
  --price_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --llm_run_dir "%RESULT_ROOT%\a12_llm_zero_shot_qwenplus_100_eventaware" ^
  --output_dir "%RESULT_ROOT%\c2_b14_llm_conditional_qwenplus_100_eventaware"

%PYTHON_EXE% "%SRC_DIR%\train_llm_price_refiner.py" ^
  --provider dashscope ^
  --data_path "%DATA_PATH%" ^
  --base_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --output_dir "%RESULT_ROOT%\a17_llm_price_refiner_qwenmax_100" ^
  --model qwen-max ^
  --max_chars 800 ^
  --max_samples_per_split 100 ^
  --request_timeout 60

%PYTHON_EXE% "%SRC_DIR%\train_llm_refiner_fusion.py" ^
  --base_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --llm_run_dir "%RESULT_ROOT%\a17_llm_price_refiner_qwenmax_100" ^
  --output_dir "%RESULT_ROOT%\c3_b14_llm_price_refiner_qwenmax_100_advgrid"

%PYTHON_EXE% "%SRC_DIR%\train_llm_price_refiner.py" ^
  --provider dashscope ^
  --data_path "%DATA_PATH%" ^
  --base_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --output_dir "%RESULT_ROOT%\a18_llm_price_refiner_qwenturbo_unc045" ^
  --model qwen-turbo ^
  --max_chars 800 ^
  --max_samples_per_split 0 ^
  --base_conf_max 0.45 ^
  --sort_by_base_conf ^
  --request_timeout 60

%PYTHON_EXE% "%SRC_DIR%\train_llm_refiner_fusion.py" ^
  --base_pred_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned" ^
  --llm_run_dir "%RESULT_ROOT%\a18_llm_price_refiner_qwenturbo_unc045" ^
  --output_dir "%RESULT_ROOT%\c3_b14_llm_price_refiner_qwenturbo_unc045_advgrid"

%PYTHON_EXE% "%SRC_DIR%\train_price_threshold_tuner.py" ^
  --base_run_dir "%RESULT_ROOT%\c3_b14_llm_price_refiner_qwenturbo_unc045_advgrid" ^
  --output_dir "%RESULT_ROOT%\c4_b14_qwenturbo_refiner_unc045_threshold_tuned"

endlocal
