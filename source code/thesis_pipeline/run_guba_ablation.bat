@echo off
setlocal

set ROOT=D:\project_gujia
set PYTHON=%ROOT%\.venv\Scripts\python.exe

%PYTHON% %ROOT%\code\thesis_pipeline\src\train_guba_ablation.py ^
  --sample_path %ROOT%\data\prototypes\guba_recent_full_20260324\dataset_guba_recent_test.csv ^
  --price_master_path %ROOT%\data\prototypes\guba_recent_full_20260324\guba_prices_master.csv ^
  --output_dir %ROOT%\results\thesis_pipeline\guba_ablation_recent_20260324

endlocal
