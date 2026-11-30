@echo off
setlocal

set ROOT=D:\project_gujia
set PYTHON=%ROOT%\.venv_thesis_pipeline\Scripts\python.exe
set DATA_PATH=%ROOT%\data\final\dataset_2025_base.csv
set RESULT_ROOT=%ROOT%\results\thesis_pipeline
set SRC_DIR=%ROOT%\code\thesis_pipeline\src

"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b2_mlp" --model_type mlp --hidden_dim 256 --dropout 0.20 --learning_rate 1e-3 --batch_size 256 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b3_lstm" --model_type lstm --hidden_dim 128 --num_layers 2 --dropout 0.20 --learning_rate 1e-3 --batch_size 256 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b4_gru" --model_type gru --hidden_dim 128 --num_layers 2 --dropout 0.20 --learning_rate 1e-3 --batch_size 256 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b5_tcn" --model_type tcn --hidden_dim 128 --dropout 0.20 --learning_rate 8e-4 --batch_size 256 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b6_transformer" --model_type transformer --hidden_dim 128 --num_layers 2 --n_heads 4 --dropout 0.20 --learning_rate 5e-4 --batch_size 128 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b7_lstm_attn" --model_type lstm_attn --hidden_dim 128 --num_layers 2 --dropout 0.25 --learning_rate 8e-4 --batch_size 256 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_deep_model.py" --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b13_gru_attn" --model_type gru_attn --hidden_dim 128 --num_layers 2 --dropout 0.25 --learning_rate 8e-4 --batch_size 256 --max_epochs 30 --patience 6
"%PYTHON%" "%SRC_DIR%\train_price_ensemble.py" --output_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" --member b3 "%RESULT_ROOT%\b3_lstm" --member b4 "%RESULT_ROOT%\b4_gru" --member b7 "%RESULT_ROOT%\b7_lstm_attn"
"%PYTHON%" "%SRC_DIR%\train_price_threshold_tuner.py" --base_run_dir "%RESULT_ROOT%\b8_price_ensemble_b3_b4_b7" --output_dir "%RESULT_ROOT%\b14_price_ensemble_b8_threshold_tuned"

"%PYTHON%" "%SRC_DIR%\summarize_price_baselines.py" --result_root "%RESULT_ROOT%" --output_csv "%RESULT_ROOT%\price_baseline_summary.csv" --output_md "%RESULT_ROOT%\price_baseline_summary.md"

endlocal
