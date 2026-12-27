# Part E — Instance postprocessing

## Research question
比较不做后处理、静态合并/过滤与密度感知策略，检验后处理对 AJI、实例计数误差、split/merge 和形态学特征的影响。

## Code
- src/postprocessing.py::refine_instances
- src/postprocessing.py::_label_density
- src/postprocessing.py::_label_area_q90
- scripts/evaluate_pipeline.py
- scripts/diagnose_d_e.py
- scripts/export_morphology.py

## Results
- Candidate comparisons: outputs/E/<method>/
- Branch diagnostics: outputs/diagnostics/D_E_diagnostics_summary.json
- Density diagnostics: outputs/diagnostics/E_density_diagnostics.csv
- Per-nucleus feature tables: outputs/morphology_features/
- Feature summary: outputs/morphology_features/summary.json

## PPT mapping
Slide 13。逐行文件映射见根目录 TABLE_INDEX.md。
