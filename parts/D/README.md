# Part D — Instance separation

## Research question
在固定 B 前景与 C 种子点条件下，比较 Watershed、K5、Space、Path 及组合策略对粘连实例边界和实例计数的影响。

## Code
- src/instance_separation.py::separate_instances
- part_d_bonus/combined.py
- part_d_bonus/boundary_bonus.py
- scripts/evaluate_pipeline.py
- scripts/diagnose_d_boundaries.py

## Results
- Candidate full-pipeline comparisons: outputs/D/<method>/
- Local boundary diagnostics: outputs/diagnostics/D_path_local_boundary.csv
- Local boundary summary: outputs/diagnostics/D_path_local_boundary_summary.json
- D/E branch diagnostics: outputs/diagnostics/D_E_diagnostics_summary.json

每个候选结果目录包含配置快照、汇总指标和逐图指标。

## PPT mapping
Slide 11。逐行文件映射见根目录 TABLE_INDEX.md。
