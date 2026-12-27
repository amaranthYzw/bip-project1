# Part A — Global-threshold foreground segmentation

## Research question
在相同 HED 特征、平滑、截断与掩膜清理条件下，只改变全局阈值算法，比较 Otsu、Yen 与 Li。

## Code
- scripts/evaluate_ab.py::global_mask
- src/preprocessing.py
- src/evaluation.py::gtmap

## Experiment rows
- A_Otsu
- A_Yen
- A_Li

## Results
- Summary: outputs/AB/summary.csv
- Per-image: outputs/AB/per_image.csv
- Protocol: outputs/AB/protocol.json

## PPT mapping
Slide 5。逐行文件映射见根目录 TABLE_INDEX.md。
