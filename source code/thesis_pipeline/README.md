# Thesis Pipeline 说明

本目录是论文主实验、预测和解释流水线。归档后的推荐项目根目录是：

```text
D:\王雷鸣——归档材料\代码与数据
```

请在该目录下准备：

```text
data/final/dataset_2025_base.csv
data/reference/stocks_master.csv
results/thesis_pipeline/
```

其中 `data` 可由同级“数据集”目录复制或重命名得到；`results/thesis_pipeline` 可由训练脚本重新生成，或从已有实验结果归档中补齐。

## 主要内容

```text
thesis_pipeline/
|- src/                         # 训练、融合、预测、解释脚本
|- mae_agent_web/               # MAE-Agent 静态展示页面
|- requirements.txt             # 主流水线依赖
|- run_*.bat / run_*.sh          # 当时使用的批处理入口
`- README.md                    # 本说明
```

## 环境安装

```powershell
cd "D:\王雷鸣——归档材料\代码与数据"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r "源代码\thesis_pipeline\requirements.txt"
```

## 常用命令

查看训练脚本参数：

```powershell
.\.venv\Scripts\python.exe "源代码\thesis_pipeline\src\train_price_deep_model.py" --help
.\.venv\Scripts\python.exe "源代码\thesis_pipeline\src\train_price_threshold_tuner.py" --help
```

离线预测示例：

```powershell
.\.venv\Scripts\python.exe "源代码\thesis_pipeline\src\predict_explainable.py" --stock_id 000792.SZ --trade_date 2025-10-14 --disable_llm_explanation --disable_live_llm_refiner --disable_online_info
```

如果需要 LLM 精修或解释，请先配置 API key。未配置时，优先使用 `--disable_llm_explanation --disable_live_llm_refiner --disable_online_info` 做离线检查。

## 路径注意事项

主脚本一般通过 `Path(__file__).resolve().parents[3]` 自动定位到 `代码与数据` 目录，因此数据默认应放在 `代码与数据\data`。少量历史脚本和 `.bat` 文件可能仍保留旧路径 `D:\project_gujia`，运行前需要手工检查和替换。
