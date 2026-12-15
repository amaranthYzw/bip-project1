# Project 1：细胞核实例分割

本仓库提供五人共用的 **Baseline v0**。获取代码后，在本地修改自己的算法即可；不要求使用 Git 进行协作。

## 1. 下载并准备数据

在终端运行：

```bash
git clone https://github.com/amaranthYzw/bip-project1.git
cd bip-project1
```

如果没有安装 Git，也可以在仓库页面点击 **Code → Download ZIP**，解压后进入工程目录。私有仓库需要访问权限，也可直接领取组长分享的 ZIP。

将老师发放的图像和 XML 标注放入 data 目录：

```text
bip-project1/
├── data/
│   ├── Tissue Images/    # 37 张原图
│   └── Annotations/      # 37 份 XML
├── src/
└── run_experiment.py
```

原始数据暂未随仓库上传，可直接使用课程发放的数据。

## 2. 安装和运行

建议使用 Python 3.12。在工程目录打开终端：

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

默认评价全部 37 张图像，终端显示最终指标。详细结果保存在 outputs/baseline_v0/。若需要原图、真值和预测的对比图，可运行：

```bash
python run_experiment.py --preview
```

### Baseline v0 结果

| 图像数 | Dice ↑ | AJI ↑ | 平均核数绝对误差 ↓ |
|---:|---:|---:|---:|
| 37 | 0.752926 | 0.438485 | 194.03 |

这是课程公开数据上的全量评估结果，不是隐藏测试成绩。[基线逐图结果](results/baseline_v0/per_image.csv)。

## 3. 修改自己的模块

| Part | 任务 | 文件 |
|---|---|---|
| A | 颜色表征 | src/preprocessing.py |
| B | 前景分割 | src/foreground.py |
| C | 种子检测 | src/seed_detection.py |
| D | 实例分离 | src/instance_separation.py |
| E | 后处理和形态分析 | src/postprocessing.py、src/morphology.py |

保留一份原始 v0，复制一份用于开发。只修改本人负责的模块，保持函数签名和输入输出兼容，其他模块与公共评价代码不变。

公共配置文件为 configs/baseline_v0.yaml。每个人只能修改或新增自己模块的配置项：A → preprocessing，B → foreground，C → seed_detection，D → instance_separation，E → postprocessing。其他配置项保持 v0。交付时提供自己模块最终使用的配置子字典即可，不需要提交整个公共配置文件。

每次修改后直接运行 `python run_experiment.py`，比较全量37张的 Dice、AJI 和核数误差。需要额外参数时，在自己的配置项中增加；辅助函数和依赖按需增加。若使用有监督机器学习，需额外避免训练和评价数据重叠；正式预测不可读取 XML 或外部数据。

## 4. 研究记录

- **代码：** 在飞书对应 Part 中直接使用代码块记录改好的算法，注明文件路径及最终配置；其他必要文件可附在文档内。
- **实验：** 在[飞书文档](https://my.feishu.cn/wiki/Boz6wytP0iNxPtkvwPDcQ8O3nyh)自己的 Part 下，用图、表和文字展示不同方法的实验对比、失败案例分析及逐步迭代逻辑。原始实验结果文件留在本地，无需统一提交。

五人的具体任务和接口见飞书文档。

<details>
<summary>技术说明（遇到问题时查看）</summary>

- configs/baseline_v0.yaml 为默认参数（采用 JSON 语法）。run_experiment.py 支持 --config、--data-dir、--output-dir。
- outputs/ 保存本地结果；--preview 生成原图、真值、预测三联图。再次运行默认命令会覆盖同名结果，需保留时使用不同输出目录。
- 依赖在 macOS / Python 3.12 环境验证过，Windows/Linux 新环境尚未验证。
- Python AJI 遵循老师的原始 AJI 定义；XML 光栅化可能与 MATLAB 有细微差异，最终以助教评估为准。
- v0 保留无种子连通域、固定种子间距等原算法缺陷；37 张均已正常运行。形态特征质心采用1起始坐标，最终提交前需核对课程口径。
- 可运行 python -m unittest discover -s tests 检查基础接口。

</details>
