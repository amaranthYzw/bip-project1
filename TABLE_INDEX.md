# PPT 实验表格证据索引（A–E）

本文件以当前 15 页汇报稿的页码为索引。路径均相对于仓库根目录。summary 是表格汇总来源，per_image 是逐图明细来源；核对某个数值时，应同时检查两者。

## Slide 5 — Part A：全局阈值前景分割

| PPT 表格行 | 方法 | 实现代码 | 结果 |
|---|---|---|---|
| A_Otsu | Otsu | scripts/evaluate_ab.py::global_mask | outputs/AB/summary.csv 中 A_Otsu；逐图 outputs/AB/per_image.csv |
| A_Yen | Yen | scripts/evaluate_ab.py::global_mask | outputs/AB/summary.csv 中 A_Yen；逐图 outputs/AB/per_image.csv |
| A_Li | Li | scripts/evaluate_ab.py::global_mask | outputs/AB/summary.csv 中 A_Li；逐图 outputs/AB/per_image.csv |

共享预处理：src/preprocessing.py。A 的公共后处理和阈值前景掩膜实现见 scripts/evaluate_ab.py。

## Slide 7 — Part B：局部自适应前景分割

| PPT 表格行 | 方法 / 配置 | 实现代码 | 结果 |
|---|---|---|---|
| B_CBM_offset_0.2 | CBM，offset=0.2 | src/foreground.py、scripts/evaluate_ab.py | outputs/AB/summary.csv、outputs/AB/per_image.csv |
| B_CBM_weight_0.4 | CBM，local_weight=0.4 | 同上 | 同上 |
| B_CBM_weight_0.6 | CBM，local_weight=0.6 | 同上 | 同上 |
| B_CBM_offset_0.3 | CBM，offset=0.3 | 同上 | 同上 |
| B_CBM_no_rescue | CBM，不启用 DoG rescue | 同上 | 同上 |
| B_fixed_window50 | 固定窗口 50 | 同上 | 同上 |
| B_CBM_offset_0.4 | CBM，offset=0.4 | 同上 | 同上 |
| B_CBM_weight_0.8 | CBM，local_weight=0.8 | 同上 | 同上 |

B 的全流程对照（固定 C/D/E，只改变 B）：

| PPT 表格行 | 配置文件 | 汇总与逐图结果 |
|---|---|---|
| B_CBM_weight_0p4 | configs/B_CBM_weight_0p4.json | outputs/B/B_CBM_weight_0p4/ |
| B_CBM_weight_0p8 | configs/B_CBM_weight_0p8.json | outputs/B/B_CBM_weight_0p8/ |
| B_CBM_offset_0p2 | configs/B_CBM_offset_0p2.json | outputs/B/B_CBM_offset_0p2/ |
| B_CBM_offset_0p4 | configs/B_CBM_offset_0p4.json | outputs/B/B_CBM_offset_0p4/ |
| B_CBM_no_rescue | configs/B_CBM_no_rescue.json | outputs/B/B_CBM_no_rescue/ |
| B_fixed_window50 | configs/B_fixed_window50.json | outputs/B/B_fixed_window50/ |

核心实现：src/foreground.py::segment_foreground、_cbm_mean 及 DoG rescue 相关函数。

## Slide 9 — Part C：种子点检测

独立种子点评价表：

| PPT 表格行 | 配置文件 | 实现代码 | 结果 |
|---|---|---|---|
| C_smooth_125_d7 | configs/C_smooth_125_d7.json | src/seed_detection.py、scripts/evaluate_c.py | outputs/C/summary.csv、outputs/C/per_image.csv |
| C_FINAL_smooth_100_d7 | configs/C_FINAL_smooth_100_d7.json | 同上 | 同上 |
| C_adaptive_policy | configs/C_adaptive_policy.json | 同上 | 同上 |
| C_smooth_075_d7 | configs/C_smooth_075_d7.json | 同上 | 同上 |
| C_fixed_peak | configs/C_fixed_peak.json | 同上 | 同上 |
| C_hmaxima | configs/C_hmaxima.json | 同上 | 同上 |
| C_adaptive_nms | configs/C_adaptive_nms.json | 同上 | 同上 |
| C_multiscale_log | configs/C_multiscale_log.json | 同上 | 同上 |

C 的全流程对照（固定 B/D/E，只改变 C）：

| PPT 表格行 | 结果目录 |
|---|---|
| C_fixed_peak | outputs/C/C_fixed_peak/ |
| C_smooth_075_d7 | outputs/C/C_smooth_075_d7/ |
| C_smooth_125_d7 | outputs/C/C_smooth_125_d7/ |
| C_hmaxima | outputs/C/C_hmaxima/ |
| C_adaptive_nms | outputs/C/C_adaptive_nms/ |
| C_multiscale_log | outputs/C/C_multiscale_log/ |
| C_adaptive_policy | outputs/C/C_adaptive_policy/ |

每个目录包含 config.json、summary.json 和 per_image.csv。评价口径见 outputs/C/protocol.json。

## Slide 11 — Part D：粘连实例分离

| PPT 表格行 | 配置文件 | 实现代码 | 结果目录 |
|---|---|---|---|
| D_watershed | configs/D_watershed.json | src/instance_separation.py | outputs/D/D_watershed/ |
| D_K5 | configs/D_K5.json | part_d_bonus/combined.py | outputs/D/D_K5/ |
| D_Space | configs/D_Space.json | part_d_bonus/combined.py | outputs/D/D_Space/ |
| D_K5_Path | configs/D_K5_Path.json | part_d_bonus/combined.py、boundary_bonus.py | outputs/D/D_K5_Path/ |
| D_SpacePath | configs/D_SpacePath.json | 同上 | outputs/D/D_SpacePath/ |
| D_K5_SpacePath | configs/D_K5_SpacePath.json | 同上 | outputs/D/D_K5_SpacePath/ |
| Final D (Path) | configs/D_FINAL_Path.json / configs/FINAL_LOCKED.json | 同上 | outputs/FINAL_LOCKED_RERUN/ |

局部边界证据：outputs/diagnostics/D_path_local_boundary.csv 与 D_path_local_boundary_summary.json。D/E 分支诊断：outputs/diagnostics/D_E_diagnostics_summary.json。

## Slide 13 — Part E：实例后处理

| PPT 表格行 | 配置文件 | 实现代码 | 结果目录 |
|---|---|---|---|
| E_none | configs/E_none.json | src/postprocessing.py::refine_instances | outputs/E/E_none/ |
| E_static_merge140_remove70 | configs/E_static_merge140_remove70.json | 同上 | outputs/E/E_static_merge140_remove70/ |
| E_density_gain | configs/E_density_gain.json | 同上 | outputs/E/E_density_gain/ |
| Final E (density + area) | configs/E_FINAL_density_area.json / configs/FINAL_LOCKED.json | 同上 | outputs/FINAL_LOCKED_RERUN/ |

补充证据：
- 分支触发与实例变化：outputs/diagnostics/D_E_diagnostics_summary.json、outputs/diagnostics/E_density_diagnostics.csv。
- 逐核形态学特征：outputs/morphology_features/。
- 形态学汇总：outputs/morphology_features/summary.json。

## Slide 14 — 最终整合 Pipeline

最终配置：configs/FINAL_LOCKED.json。

| 结果类型 | 文件 |
|---|---|
| 全部 37 张图像的汇总指标 | outputs/FINAL_LOCKED_RERUN/summary.json |
| 全部 37 张图像的逐图指标 | outputs/FINAL_LOCKED_RERUN/per_image.csv |
| 实际运行配置快照 | outputs/FINAL_LOCKED_RERUN/config.json |

## 核验规则

- summary.csv / summary.json 是 PPT 汇总表的直接数值来源。
- per_image.csv 是逐图复核和重新统计的依据。
- 每个全流程候选的 config.json 是该次实验的参数快照。
- 不要将 A/B 的前景像素指标与 C/D/E 的实例级指标混为同一评价口径。
