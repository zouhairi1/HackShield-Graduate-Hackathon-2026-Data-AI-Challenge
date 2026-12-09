# Image agent on real photos — VehiDE validation *(measured)*

Model `nvidia:moonshotai/kimi-k3.1-pro` · sample 100 of 2,324 validation images (seed 0) · answered by the model 100/100

| Metric | Value |
|---|---|
| Damage detected (recall, every image is damaged) | 92.0% |
| Inconclusive (null → human review) | 2.0% |
| Said "no damage" (false negative) | 6.0% |
| Description names an annotated damage type | 87.0% |
| Severe classes (missing part, broken glass, hole) rated moderate/severe | 82.6% (46 images) |
| Latency per image mean / p95 | 74.0 s / 147.6 s |
| Tokens per image (input / output) | 1996 / 195 |
| Cost | $0.0 (NVIDIA trial credits) |

| VehiDE class | Images | Type named |
|---|---|---|
| tray_son (scratch / paint damage) | 45 | 82% |
| mop_lom (dent) | 36 | 78% |
| rach (tear / crack) | 29 | 59% |
| be_den (broken lamp) | 20 | 70% |
| mat_bo_phan (missing part) | 21 | 71% |
| thung (hole / puncture) | 12 | 42% |
| vo_kinh (broken glass) | 15 | 93% |

Severity distribution: {'none': 6, 'minor': 27, 'moderate': 49, 'severe': 16, 'unknown': 2}

Limitations: VehiDE contains only damaged cars: no negatives, so precision / false-positive rate cannot be measured here; damage type agreement is a keyword match on free text.
