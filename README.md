# KGIE：知识图谱信息抽取学习与复现

这是一个面向知识图谱初学者的 8 周中文信息抽取课程项目，覆盖：

- 命名实体识别：BiLSTM-CRF、BERT-CRF
- 关系分类：BERT Entity Marker
- 流水线三元组抽取：NER -> RE
- 联合三元组抽取：CasRel
- 实体级与三元组级严格匹配评测
- LLM 结构化抽取对照实验

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

上述 PyPI 安装在 Windows 上可能得到 CPU 版 PyTorch。需要使用 RTX 3050 训练时，请先按
[PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)安装与本机驱动匹配的 CUDA 版
PyTorch，再安装其余依赖。程序会在 CUDA 可用时自动启用 GPU 和配置中的混合精度，否则回退到 CPU。

准备数据：

```powershell
python code/run.py prepare --dataset cluener --input datasets/raw/cluener --output datasets/processed/cluener
python code/run.py prepare --dataset duie --input datasets/raw/duie --output datasets/processed/duie
```

运行小型演示（无需下载公开数据）：

```powershell
python code/run.py train --config configs/smoke_bilstm_crf.yaml
python code/run.py evaluate --config configs/smoke_bilstm_crf.yaml --checkpoint experiments/smoke_bilstm_crf/best.pt
python code/run.py predict --config configs/smoke_bilstm_crf.yaml --checkpoint experiments/smoke_bilstm_crf/best.pt --text "马云创立了阿里巴巴。"
```

完整课程入口见 [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md)，数据说明见
[datasets/README.md](datasets/README.md)。所有实验结果默认写入 `experiments/`。

## 统一数据格式

字符区间采用 Python 的左闭右开约定 `[start, end)`：

```json
{"id":"sample-001","text":"马云创立了阿里巴巴。","entities":[{"start":0,"end":2,"text":"马云","type":"人物"},{"start":5,"end":9,"text":"阿里巴巴","type":"公司"}],"triples":[{"subject":"马云","predicate":"创始人","object":"阿里巴巴","subject_span":[0,2],"object_span":[5,9]}]}
```

## 命令接口

- `prepare`：转换并校验公开数据集。
- `train`：读取 YAML 配置，训练并保存 `best.pt`、`history.json`。
- `evaluate`：加载检查点，输出实体级或三元组级 P/R/F1。
- `predict`：对单条中文文本输出 JSON。
- `pipeline`：串联 NER 与关系分类检查点。
- `llm-prompt` / `llm-validate`：生成结构化抽取提示并校验 LLM JSON 输出。

PowerShell 中建议把 LLM 响应保存为 UTF-8 JSON 文件，再使用
`llm-validate --text "..." --response-file response.json`，避免命令行转义破坏双引号。

运行测试：

```powershell
python -m pytest -q
```
