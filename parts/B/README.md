# Part B — Local-adaptive foreground segmentation

## Research question
比较固定窗口局部阈值与 CBM 自适应窗口策略，并检验局部融合权重、偏移量和 DoG 小区域恢复的影响。

## Code
- src/foreground.py::segment_foreground
- src/foreground.py::_cbm_mean
- scripts/evaluate_ab.py
- 全流程受控对照入口：scripts/evaluate_pipeline.py

## Direct foreground experiment rows
B_CBM_offset_0.2、B_CBM_weight_0.4、B_CBM_weight_0.6、B_CBM_offset_0.3、B_CBM_no_rescue、B_fixed_window50、B_CBM_offset_0.4、B_CBM_weight_0.8。

结果：outputs/AB/summary.csv 和 outputs/AB/per_image.csv。

## Full-pipeline experiment rows
B_CBM_weight_0p4、B_CBM_weight_0p8、B_CBM_offset_0p2、B_CBM_offset_0p4、B_CBM_no_rescue、B_fixed_window50。

每个实验在 configs/ 下有配置，在 outputs/B/ 下有 config.json、summary.json 和 per_image.csv。

## PPT mapping
Slide 7。逐行文件映射见根目录 TABLE_INDEX.md。
