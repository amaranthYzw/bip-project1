# Part C — Seed detection

## Research question
在固定 B 前景掩膜的条件下，比较不同种子点检测策略的实例覆盖率、精确率、召回率、F1 与定位误差，并检查其对完整实例分割的影响。

## Code
- src/seed_detection.py::detect_seeds
- scripts/evaluate_c.py — independent seed evaluation
- scripts/evaluate_pipeline.py — full-pipeline evaluation

## Independent seed evaluation
- Summary: outputs/C/summary.csv
- Per-image: outputs/C/per_image.csv
- Protocol and pseudo-centre definition: outputs/C/protocol.json

## Full-pipeline comparisons
outputs/C/<method>/ 中每个候选目录包含 config.json、summary.json 和 per_image.csv。

## Important metric caveat
XML-derived geometric centres are pseudo-centres, not manually annotated biological centres. Seed precision/recall/F1 are instance-point matching metrics and should not be conflated with pixel-level foreground metrics.

## PPT mapping
Slide 9。逐行文件映射见根目录 TABLE_INDEX.md。
