# Source Map

本目录保存主流水线的 Python 源码。优先从下列入口开始：

| 脚本 | 用途 |
| --- | --- |
| `prepare_data.py` | 读取主数据表并准备训练、验证、测试数据 |
| `train_price_deep_model.py` | 训练价格序列深度模型，支持 LSTM、GRU、TCN、Transformer 等 |
| `train_price_ensemble.py` | 对多个价格模型做验证集权重搜索和集成 |
| `train_price_threshold_tuner.py` | 在验证集上调节涨/跌方向阈值 |
| `train_text_tfidf.py` | 文本 TF-IDF 轻量 baseline |
| `train_text_bert.py` | BERT 文本 baseline |
| `train_llm_zero_shot.py` | 调用 OpenAI/DashScope 兼容 LLM 做 zero-shot 文本预测 |
| `train_llm_price_refiner.py` | 用 LLM 对价格分支预测进行公告文本精修 |
| `train_llm_refiner_fusion.py` | 搜索 LLM 精修结果与价格分支的融合规则 |
| `predict_explainable.py` | 面向单只股票、单个交易日的预测与解释入口 |
| `explainability_agent.py` | MAE-Agent 后验解释模块 |
| `online_info.py` | 在线资讯检索与缓存 |
| `explainable_ui.py` | 本地桌面解释界面 |
| `run_literature_approx_baselines.py` | 近似复现若干文献 baseline |

## 默认路径

主脚本通常把 `D:\王雷鸣——归档材料\代码与数据` 识别为项目根目录，并默认读取：

```text
data/final/dataset_2025_base.csv
data/reference/stocks_master.csv
results/thesis_pipeline/
```

如果只保留了“数据集”目录，请先复制或重命名为同级 `data` 目录，或在命令行参数中显式传入数据路径。

## 运行建议

- 先用 `--help` 查看参数，不要直接运行历史批处理。
- 深度模型和 LLM 脚本会写出较多结果文件，建议提前创建 `results/thesis_pipeline`。
- 需要离线验证预测入口时，使用 `predict_explainable.py` 并加上 `--disable_llm_explanation --disable_live_llm_refiner --disable_online_info`。
- 如果脚本报缺少旧结果目录，说明该入口依赖已经训练好的模型或预测表；需要先重新训练，或从实验结果归档中补齐对应目录。
