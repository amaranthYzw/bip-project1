# BIP Project 1 — A–E 实验代码与结果

本仓库整理 A、B、C、D、E 五个实验部分。目标是让每位组员都能从 PPT 表格追溯到算法实现、实验配置、汇总指标和 37 张图像的逐图结果。

**PPT 表格 → TABLE_INDEX.md → Part README → 代码 / 配置 / 结果文件** 是主要阅读路径。

## 1. 项目范围

- 数据：课程提供的 37 张 H&E 图像及其 XML 标注。
- A：全局阈值前景分割（Otsu / Yen / Li）。
- B：局部自适应前景分割（CBM、固定窗口、参数敏感性、DoG 小区域恢复）。
- C：种子点检测（Fixed Peak、Smoothed Peak、H-maxima、Adaptive NMS、Multi-scale LoG 等）。
- D：粘连实例分离（Watershed、K5、Space、Path 及组合方法）。
- E：实例后处理（无后处理、静态策略、密度感知策略、面积策略）。
- 最终整合结果：configs/FINAL_LOCKED.json 与 outputs/FINAL_LOCKED_RERUN/。

A 与 B 是两条并行的前景分割路线；最终整合 Pipeline 采用 B，然后依次经过 C、D、E。

## 2. 目录结构

    .
    ├── README.md
    ├── TABLE_INDEX.md
    ├── requirements.txt
    ├── configs/                 # A–E 对照配置与最终锁定配置
    ├── parts/                   # A–E 各自的入口说明
    ├── src/                     # 共享预处理、A/B/C/D/E 算法、评价与 I/O
    ├── part_d_bonus/            # D 的 Path / K5 / Space 等扩展实现
    ├── scripts/                 # 实验入口、全流程对照、诊断与特征导出
    └── outputs/
        ├── AB/                  # A/B 前景分割直接评价
        ├── B/ C/ D/ E/          # 固定其他模块后的全流程受控对照
        ├── FINAL_LOCKED_RERUN/  # 最终配置逐图结果
        ├── diagnostics/         # D/E 诊断
        ├── morphology_features/ # 逐核形态学特征结果
        ├── paired_bootstrap.csv
        └── 实验结果汇总.md

原始图像、XML 和逐图标签 TIFF 不放在公开仓库中。逐图指标 CSV、实验配置、诊断 CSV/JSON 和形态特征结果均已保留。

## 3. 每位组员从哪里开始

| 部分 | 先读 | 核心代码 | 结果入口 |
|---|---|---|---|
| A | parts/A/README.md | scripts/evaluate_ab.py、src/preprocessing.py | outputs/AB/summary.csv |
| B | parts/B/README.md | src/foreground.py、scripts/evaluate_ab.py | outputs/AB/summary.csv、outputs/B/ |
| C | parts/C/README.md | src/seed_detection.py、scripts/evaluate_c.py | outputs/C/summary.csv、outputs/C/ |
| D | parts/D/README.md | src/instance_separation.py、part_d_bonus/ | outputs/D/、outputs/diagnostics/ |
| E | parts/E/README.md | src/postprocessing.py、scripts/export_morphology.py | outputs/E/、outputs/morphology_features/ |

逐页、逐表、逐实验行的证据位置见 TABLE_INDEX.md。

## 4. 环境配置

建议 Python 3.10–3.12。

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

将课程数据放在本地任意位置，目录结构应为：

    Tissue Images/
      *.tif 或 *.tiff
    Annotations/
      与图像同名的 *.xml

设置数据路径（不需要移动或上传数据）：

    export BIP_IMAGE_DIR="/absolute/path/to/Tissue Images"
    export BIP_ANNOTATION_DIR="/absolute/path/to/Annotations"

Windows PowerShell：

    $env:BIP_IMAGE_DIR = "D:\path\to\Tissue Images"
    $env:BIP_ANNOTATION_DIR = "D:\path\to\Annotations"

如果不设置环境变量，程序默认读取仓库下的 data/Tissue Images 和 data/Annotations。

所有评价入口都会检查图像数量是否为 37。XML 只在预测后用于评价、参考中心构造或特征误差分析，不参与算法推理。

## 5. 复现实验

### A/B 前景分割直接对照

    python scripts/evaluate_ab.py --output outputs/reproduced/AB

输出 per_image.csv、summary.csv 和 protocol.json。

### C 种子点独立评价

    python scripts/evaluate_c.py --output outputs/reproduced/C

输出逐图种子点匹配结果、汇总指标和评价协议。

### B/C/D/E 全流程受控对照

    python scripts/run_pipeline_matrix.py --groups B C D E --output-root outputs/reproduced

每次实验固定其余模块，只替换目标模块配置。也可以只运行一个部分，例如 --groups D。

### 单个配置的最终实例分割评价

    python scripts/evaluate_pipeline.py --config configs/D_FINAL_Path.json --output outputs/reproduced/D_FINAL_Path

### D/E 诊断与 E 形态特征导出

    python scripts/diagnose_d_e.py
    python scripts/diagnose_d_boundaries.py
    python scripts/export_morphology.py

以上脚本默认写入 outputs/ 下对应目录。若要保留当前仓库中的历史结果，请先备份，或在独立副本中运行。

## 6. 结果口径与解释边界

- 除 C 的种子点独立评价明确标注为 pooled/micro 统计外，报告中的全流程指标为 37 张图像逐图宏平均。
- AJI 使用当前实现的 original AJI，不是 AJI+。
- C 的参考中心由 XML 多边形计算几何质心，是 geometric pseudo-centre，不是人工标注的生物学中心。
- 37 张图像参与过实验探索与参数选择，因此这些结果是课程开发数据上的实验结果，不应表述为独立测试集上的泛化估计。
- 结果汇总与配对 Bootstrap 见 outputs/实验结果汇总.md 和 outputs/paired_bootstrap.csv。

## 7. 证据完整性

TABLE_INDEX.md 为 PPT 每张实验表建立了明确映射。每个实验结果至少应能找到对应代码入口、配置或方法参数、summary.csv / summary.json、per_image.csv，以及必要的诊断结果。

如果某个 PPT 数字无法在上述结果文件中定位，不应直接引用，应该先补齐实验或修正 PPT。

## 8. Course submission package

The separate `course_submission/` directory is the minimal, self-contained package for the course's image-only quantitative evaluation. It contains the required two-argument `run_submission.py` entry point, the complete runtime source, the locked A–E configuration, dependencies, and an optional training-set evaluator.

For the exact submission instructions, see [course_submission/README.md](course_submission/README.md).

Run from inside that directory:

```bash
python -m pip install -r requirements.txt
python run_submission.py "tissue test" "liuyuanchao+output"
```

The inference entry point processes TIFF images only. It does not load XML annotations, training labels, or external data.
