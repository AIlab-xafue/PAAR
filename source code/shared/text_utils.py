# src/utils_text.py
import re

def safe_tokenize_cn(text: str):
    """
    用于 TF-IDF word 通道的 tokenizer。
    优先 jieba；如果没有安装，就用 regex 粗切词（baseline 足够）。
    """
    try:
        import jieba
        return [w for w in jieba.lcut(text) if w.strip()]
    except Exception:
        return re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+", text)