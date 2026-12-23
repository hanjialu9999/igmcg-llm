# scripts/data/

预训练语料获取脚本。

| 文件 | 说明 |
|------|------|
| `download_pretrain_data.py` | 下载 / 准备预训练语料。常用：`python scripts/data/download_pretrain_data.py --prepare`。生成的语料落在 `data/pretrain_corpus/`（本地，不纳入 git）。 |
| `fetch_ms_corpus.py` | 从 ModelScope 自动下载多领域语料（需装 modelscope 的 venv），并增量重建 `merged.txt`（去重已含基底），详细说明见 `data/pretrain_corpus/MANUAL.md`。 |
