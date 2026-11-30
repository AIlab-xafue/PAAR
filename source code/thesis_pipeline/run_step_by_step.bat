@echo off
set DATA_PATH=D:\project_gujia\data\final\dataset_2025_base.csv
set RESULT_ROOT=D:\project_gujia\results\thesis_pipeline

python src\prepare_data.py --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\data"
python src\train_b1_price_logreg.py --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\b1"
python src\train_text_bert.py --data_path "%DATA_PATH%" --output_dir "%RESULT_ROOT%\a6_headtail" --model_name_or_path hfl/chinese-roberta-wwm-ext --text_mode headtail --max_length 128 --num_train_epochs 2 --learning_rate 1e-5
python src\train_c1_late_fusion.py --data_path "%DATA_PATH%" --price_pred_dir "%RESULT_ROOT%\b1" --text_pred_dir "%RESULT_ROOT%\a6_headtail" --output_dir "%RESULT_ROOT%\c1"
python src\train_our_method_eegf.py --data_path "%DATA_PATH%" --price_pred_dir "%RESULT_ROOT%\b1" --text_model_name_or_path hfl/chinese-roberta-wwm-ext --output_dir "%RESULT_ROOT%\eegf" --max_length 192 --num_train_epochs 2 --learning_rate 1e-5 --top_k_blocks 6
