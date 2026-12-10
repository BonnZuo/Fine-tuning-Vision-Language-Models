# 面向图表问答的视觉语言模型微调与证据定位
# Language Models and Evidence Localization for Chart Consultants

输入一张图表和一个问题，输出简短答案和支持答案的一个或多个矩形框。以单卡 RTX 4090 为目标开发环境。

## 目录与入口

| 路径 | 职责 |
|---|---|
| scripts/resolution_baseline.py | 已有实验入口，运行原图与缩小图配对推理 |
| experiments/resolution/ | 首轮 20 道验证题的逐题预测归档 |
| configs/lora_4090.toml | 首轮 LoRA 训练参数草案 |
| data/examples/、data/annotations/ | 真实图表和一条人工证据标注，用于核对坐标 |
| src/chartqa/data/ | JSONL 与图片校验、全图缩放和坐标转换 |
| src/chartqa/training/ | Qwen3-VL 的共同提示、监督目标与损失掩码 |
| src/chartqa/evaluation/ | JSON 解析、答案与证据框评测 |
| app/ | 后续实现 Gradio 图表上传与预测框叠加 |
| runs/ | 每次运行生成的预测、配置、权重与日志 |

在 4090 的既有 CUDA 环境安装 requirements.txt 中的推理依赖，然后从项目根目录运行：

```sh
python scripts/resolution_baseline.py --limit 2 --out runs/smoke
```

## M1 数据和坐标验收（CPU）

M1 只需 Pillow 和 pytest，无需 CUDA 或模型权重。建议使用 Python 3.11 的独立环境：

```sh
python -m pip install -r requirements-data.txt
python scripts/validate_data.py --annotations data/annotations/example.jsonl --data-root data
python scripts/preview_evidence.py --annotations data/annotations/example.jsonl --data-root data --id chartqa-val-1309 --max-side 320 --out runs/m1
python -m pytest -q tests/test_data.py
```

预览输出 `runs/m1/original.png`、`scaled.png` 和 `coordinates.json`。红框表示类别，绿框表示数值，蓝框表示图例。报告记录原图、缩图、归一化坐标及逆变换结果；缩放按实际取整后的宽高分别计算。缺失或 null 的 evidence 表示未标注，空数组表示已确认无框。像素框使用右下开区间；归一化导致框退化时会报错。

本次 CPU 验收环境为 Python 3.14、Pillow 11.3.0、pytest 9.2.0，14 项测试通过；Python 3.11 及 GPU 环境尚未实测。M4 的本地演示仍待实现。

## M2 合成数据和离线评测（CPU）

安装 `python -m pip install -r requirements-evaluation.txt`。生成数据时指定一个不存在的目录名，避免覆盖已有数据：

```sh
python scripts/generate_synthetic.py --data-root data --name synthetic_v1 --count 20 --val-count 4 --seed 42
python scripts/validate_data.py --annotations data/synthetic_v1/train.jsonl --data-root data
python scripts/validate_data.py --annotations data/synthetic_v1/val.jsonl --data-root data
python -m pytest -q tests/test_data.py tests/test_evaluation.py
```

生成器按图表划分训练集和验证集，输出各自 JSONL、PNG 和含种子、图表 ID、Matplotlib 版本的 `manifest.json`。标注同时保存图表数值、样式与目标索引；文字框由最终绘图画布的文字范围计算。相同版本和字体环境下，固定种子可重现结果。当前仅生成数值查询题，验证集不应与训练集混用；真实图表评测需另备数据。

评测输入为 UTF-8 JSONL，每行形如 `{"id":"sample-id","raw_output":"模型生成的 JSON 字符串"}`。模型输出 JSON 包含字符串 `answer`，可选的 `evidence` 数组中每项包含 `role` 和整数数组 `bbox_1000`。标签由评测器单独读取，推理时不应传入标签。示例：

```sh
python scripts/evaluate.py --annotations data/synthetic_v1/val.jsonl --data-root data --predictions runs/predictions.jsonl --out runs/evaluation --label-version synthetic-v1
```

报告输出汇总 JSON 和逐题 JSONL、CSV。答案按去除首尾空白、忽略大小写的精确匹配计算；定位仅计算有正例框的样本，按角色和 IoU≥0.5 一对一匹配，先最大化匹配数再最大化 IoU 总和。联合正确要求答案正确且框全部匹配、无多框。无预测和解析失败计作失败；框标注为空或缺失的题不计入定位分母。评测按标注来源和题型分组，必须传入标签版本。

M2 已用固定种子生成两份各 8 张图的数据并逐文件比较一致，检查了训练/验证图 ID 不重叠；五类手算评测案例包含在测试中。用标签构造的预测仅用于验证评测通路，不是模型实验结果。

## M3 模型推理与 LoRA（单卡 CUDA）

先安装与显卡驱动兼容的 CUDA 版 PyTorch 和 torchvision，再执行 `python -m pip install -r requirements-training.txt`。模型可使用 Hugging Face ID 或 `--model` 指定本地目录；离线运行加 `--local-files-only`。如下使用 M2 的合成数据，输出目录必须为空或不存在：

```sh
python scripts/train_lora.py --annotations data/synthetic_v1/train.jsonl --data-root data --task answer --out runs/train_B
python scripts/train_lora.py --annotations data/synthetic_v1/train.jsonl --data-root data --task joint --out runs/train_C
python scripts/infer.py --annotations data/synthetic_v1/val.jsonl --data-root data --task joint --group A --out runs/infer_A
python scripts/infer.py --annotations data/synthetic_v1/val.jsonl --data-root data --task joint --group B --adapter runs/train_B/adapter --out runs/infer_B
python scripts/infer.py --annotations data/synthetic_v1/val.jsonl --data-root data --task joint --group C --adapter runs/train_C/adapter --out runs/infer_C
python scripts/evaluate.py --annotations data/synthetic_v1/val.jsonl --data-root data --predictions runs/infer_C/predictions.jsonl --out runs/eval_C --label-version synthetic-v1
```

使用 `--task answer` 对三组执行共同的仅答案提示，使用 `--task joint` 执行共同的答案加框提示。训练配置位于 `configs/lora_4090.toml`，B/C 应保持同一配置、样本及预算。训练时屏蔽提示、图像占位和 padding 的损失，仅更新语言层 attention q/v LoRA；无证据标注的样本只监督答案。训练目录记录数据文件哈希、样本顺序、实际配置、参数及显存，并保存 adapter；推理记录原始输出、坐标、token、耗时和可能的截断，可直接交给 M2 评测器。模型获取及推理不向提示传入标签。

本机使用 16 条训练、4 条合成验证和一条真实验证样本完成小规模运行；环境、结果与限制见 [M3 流程验证报告](experiments/m3/smoke_report.md)。该报告不能证明效果提升。

## 技术栈与训练设计

Python 3.11、CUDA 版 PyTorch、torchvision、Transformers 4.57.6、Hugging Face Datasets 和 Pillow 用于推理与预处理。基座采用 Qwen3-VL-4B-Instruct。训练阶段采用 PEFT LoRA、Accelerate 和梯度检查点。图表生成选 Matplotlib，演示选 Gradio。requirements.txt 对应当前的基线入口。

原始 JSONL 的 image 相对于 data/，原点在原图左上角。bbox_xyxy 使用像素坐标 [x_min, y_min, x_max, y_max)，右、下边界为开区间。参考答案保留原文；证据框支持多个，并区分类别、数值等角色。后续数据处理器负责把框转换到模型输出坐标系，评测与绘图时映射回原图。真实数据中缺失证据标注的样本只用于答案监督和答案评分。示例取自验证集，保留在验证侧。

计划从 ChartQA 载入真实问答，用 Matplotlib 生成具有精确证据框的图表，并人工复核一批真实图表。把同一来源图和其衍生版本放在同一数据划分。先运行原始模型，再固定训练图片、问题、优化步数和像素预算，对比只监督答案与同时监督答案及证据框。证据以结构化坐标文本生成；按角色对多框进行一对一匹配，分别报告答案准确率、IoU 和联合正确率。定位评分仅用于有区域标注的题。第 61 题的人工复核结论应作为独立勘误保存，既有结果保留原评分。

资料：[Qwen3-VL-4B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · [ChartQA 数据集](https://github.com/vis-nlp/ChartQA)
