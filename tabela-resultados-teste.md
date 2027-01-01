| Model | LR | cmAP mean (SD) | micro-mAP mean (SD) | macro-F1 mean (SD) |
|---|---:|---:|---:|---:|
| PANNs CNN14 linear | 0.003 | 0.5960 (0.0003) | 0.8094 (0.0003) | 0.5284 (0.0007) |
| PANNs CNN14 attentive | 0.003 | 0.5601 (0.0015) | 0.7876 (0.0008) | 0.5050 (0.0011) |
| AST linear | 0.001 | 0.7027 (0.0007) | 0.8662 (0.0014) | 0.6327 (0.0018) |
| AST attentive | 0.001 | 0.6925 (0.0057) | 0.8580 (0.0006) | 0.6271 (0.0010) |

Note: deltas were calculated before rounding to four decimal places. SD is across the three seeds.

Contrasts AST-CNN14 with paired recording bootstrap 95% CI:

- attentive cmap: +0.1324 [+0.1056, +0.1539]; per-seed +0.1374, +0.1281, +0.1317
- attentive micro_map: +0.0704 [+0.0664, +0.0748]; per-seed +0.0699, +0.0708, +0.0704
- attentive macro_f1: +0.1222 [+0.0911, +0.1391]; per-seed +0.1215, +0.1245, +0.1205
- linear cmap: +0.1067 [+0.0777, +0.1265]; per-seed +0.1067, +0.1058, +0.1077
- linear micro_map: +0.0568 [+0.0532, +0.0605]; per-seed +0.0575, +0.0554, +0.0576
- linear macro_f1: +0.1043 [+0.0757, +0.1250]; per-seed +0.1045, +0.1029, +0.1053

Frozen thresholds by seed:

- PANNs CNN14 linear: 42=0.20, 1332=0.20, 2026=0.20
- PANNs CNN14 attentive: 42=0.20, 1332=0.20, 2026=0.20
- AST linear: 42=0.20, 1332=0.25, 2026=0.20
- AST attentive: 42=0.25, 1332=0.20, 2026=0.25
