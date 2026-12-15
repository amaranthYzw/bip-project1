# BIP Project 1 · H&E 细胞核实例分割

**公共开发起点：Baseline v0（传统图像处理，不使用深度学习）**

本仓库是统一代码下载入口；组员无需使用 Git，也无需提交分支或 Pull Request。五人在本地独立开发，最后由组长统一集成。v0 重构自选题阶段的原始方案，37 张逐图 Dice、AJI、核数误差与历史代码完全一致。v1 等预实验改进不包含在 v0 内。

## 1. Baseline 结果

2026-12-15，本地 Python 3.12 / macOS 环境，全量 37 张课程公开图像。指标是逐图算术平均，核数误差为绝对误差。

| 数据划分 | 图像数 | Dice ↑ | AJI ↑ | 核数误差 ↓ |
|---|---:|---:|---:|---:|
| 全量 | 37 | 0.752926 | 0.438485 | 194.03 |
| dev | 28 | 0.760927 | 0.438595 | 180.39 |
| val | 9 | 0.728033 | 0.438142 | 236.44 |

- 全量平均 Precision 0.739658、Recall 0.789755。
- 预测耗时约 0.195 秒/图（仅算法，不含读写、XML、评价和可视化；实际设备与配置会影响耗时）。本次含预览的全量评估约22秒，正式输出全量约15秒。
- 37 张标签 TIFF、37 份形态特征 CSV 均通过尺寸、整数类型、ID 对应、有限值检查，保存标签复算三项指标与内存结果一致。
- [逐图结果](results/baseline_v0/per_image.csv) · [分组稳定性](results/baseline_v0/stability.csv) · [数据划分结果](results/baseline_v0/split_summary.csv)

注意：所有37张公开图均已用于早期选题探索，val 是今后冻结的内部验证集，**不是未见过的盲测集**。助教隐藏测试才是独立评估。Python 多边形光栅化与 MATLAB poly2mask 在边缘可能有差异；正式分数以助教实现为准。

## 2. 快速开始

建议使用 Python 3.12。依赖版本来自实际运行环境，Windows/Linux 的全新环境尚未测试。

打开 [仓库首页](https://github.com/amaranthYzw/bip-project1)，点击 Code → Download ZIP，解压后在终端进入解压目录。也可由组长直接发 ZIP，无需 GitHub 账号。

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

### 准备数据

将老师发放的 project1 中两个目录放入 data（或通过 --data-dir 指定原始 project1 目录）。现有仓库不含原始数据、标注或预测图像；组员可使用课程原包，或组长在课程小组内分享的完整工程包。原始 MoNuSeg 数据的许可见 [官方数据页](https://monuseg.grand-challenge.org/Data/)（CC BY-NC-SA 4.0）；课程发放版本是否有额外限制应另行确认。

```text
data/
├── Tissue Images/
│   ├── TCGA-...tif
│   └── ...
└── Annotations/
    ├── TCGA-...xml
    └── ...
```

### 运行实验

```bash
# 全量基线复现（不用于反复调参）
python run_experiment.py --config configs/baseline_v0.yaml --split all --output-dir outputs/baseline_v0 --preview
# 开发集比较算法
python run_experiment.py --config configs/baseline_v0.yaml --split dev --output-dir outputs/v0_dev
# 冻结方案后验证
python run_experiment.py --config configs/baseline_v0.yaml --split val --output-dir outputs/v0_val
```

指定原课程目录的例子：

```bash
python run_experiment.py --data-dir "../project_2027/project1" --split all
```

输出：per_image.csv、summary.csv、stability.csv、config.json。加 --preview 后输出原图、人工真值、预测标签三联图。outputs/ 默认忽略，不提交大图。重要逐图 CSV、配置和总结可复制至 results/<实验编号>/，以便复现。

## 3. 五人模块接口

| Part | 文件 | 函数 | v0 实现 |
|---|---|---|---|
| A | src/preprocessing.py | preprocess(image, config) | HED H 通道 |
| B | src/foreground.py | segment_foreground(features, config) | Gaussian σ=1、Otsu、开运算半径1、填孔、面积≥30 |
| C | src/seed_detection.py | detect_seeds(features, mask, config) | EDT + peak_local_max，min_distance=8，默认排除边缘 |
| D | src/instance_separation.py | separate_instances(features, mask, markers, config) | 负 EDT marker-controlled watershed |
| E | src/postprocessing.py | refine_instances(image, labels, config) | 恒等操作 |
| E | src/morphology.py | extract_features(labels) | 逐实例 regionprops |

输入 RGB uint8，特征图为 H×W 浮点矩阵（值越大核特征越强），mask 为 bool，markers/labels 为非负整数图。种子位于 mask 内且独立编号。各模块收到自身配置子字典。完整流程见 src/pipeline.py。

## 4. 协作方式

- 下载并保留一份原始 v0 ZIP 作为备份，再复制一份到本地工作目录（例如 part-c），不要修改公共 v0 配置。无需学习 Git。
- 复制 configs/baseline_v0.yaml 为个人实验配置，例如 configs/c_001.yaml。现阶段 .yaml 文件使用 JSON 语法（YAML 1.2 的子集），以免额外引入解析依赖。
- 只修改本人负责的模块及实验配置，其他模块、数据划分和指标保持固定。公共改动需要全组确认。
- 以 configs/splits.json 为准，按 TCGA 病例标识分组、随机种子42划分 dev 28 / val 9。开发集选参数；验证集冻结后使用。
- 实验记录至少包含：相对 v0 的改动、数据划分、三项公共指标、模块专属指标、代表性成功与失败案例、复现命令及本地实验编号。
- 完成后将本人修改的模块、辅助代码、实验配置、模型（如有）、指标 CSV 和复现说明打成 ZIP（如 Part_C_姓名_v1.zip），通过飞书交给组长；不必提交整份数据或上传 GitHub。
- 详细分工、产出要求和个人结论在[飞书协作文档](https://my.feishu.cn/wiki/Boz6wytP0iNxPtkvwPDcQ8O3nyh)维护。
- 集成时在 dev 比较组合，冻结后验证。不得把真值或外部数据传入正式预测程序。

## 5. 正式提交入口

```bash
python run_submission.py "tissue test" "组长拼音+output"
```

输入目录只需 tif/tiff 图像，不需要 XML。入口自动创建输出目录，每张图生成 NAME_labels.tif（单通道无损 uint16/uint32 正整数 ID）和 NAME_features.csv。

CSV 字段：ID、CentroidX、CentroidY、Area、Perimeter、Circularity、Eccentricity、Solidity、AspectRatio。质心采用 MATLAB 风格的 1 起始像素坐标；周长用 skimage 估计，长短轴比用拟合椭圆轴长比，零周长或退化短轴约定为0。最终提交前和助教示例进一步核对坐标及测量口径。当前入口固定 v0 配置，最终组装方案时再统一更新。

## 6. 目录结构

```text
bip-project1/
├── src/                     # A–E 模块与公共工具
├── configs/                 # 冻结基线配置、数据划分
├── tests/                   # 基础单元测试
├── results/baseline_v0/     # 37张基线实测 CSV
├── run_experiment.py        # 本地评价
├── run_submission.py        # 正式推理
├── requirements.txt
└── README.md
```

## 7. 已知限制

- v0 故意保留原算法缺陷：部分连通域无有效种子、种子数量与尺寸固定、染色不自适应、无实例后处理。不要在未记录的情况下悄悄修复公共基线。
- HED 数值转换曾出现底层 NumPy 警告；当前检查特征是否有限，37张均正常完成。正式测试遇到非有限值会报错，后续需要 A 或公共工程修复并重新记录基线。
- Python AJI 实现为原始 AJI（一个预测可对应多个真值），不是 AJI+。已通过粘连示例、空图与输出一致性测试，未与 MATLAB 逐图交叉运行。

