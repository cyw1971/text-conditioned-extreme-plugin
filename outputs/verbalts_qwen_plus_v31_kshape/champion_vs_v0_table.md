# Synth-EX (VerbalTS-Qwen3 Host): V0 vs Champion (V3.1 smooth_out, t_ca=20)

## 1. `test_id` (In-Distribution, N=1000)

| Metric | V0 (VerbalTS-Qwen3) | Champion (V3.1 smooth_out) | Delta |
| :--- | :---: | :---: | :---: |
| `CTTP ↑` | 38.68 | **44.26** | +5.58 |
| `J-FTSD ↓` | 0.6271 | **0.5712** | -0.0559 |
| `FID ↓` | 0.2728 | **0.2708** | -0.0020 |
| `ACCR-All ↑` | 0.4574 | **0.5064** | +4.90 pp |
| `Extreme-Hit ↑` | 0.2766 | **0.7660** | +48.94 pp |
| `Sub-Compliance ↑` | 0.6979 | **0.8290** | +13.11 pp |
| `Double-Peak-Recall ↑` | 0.1330 | **0.2580** | +12.50 pp |
| `False-Trigger-Rate ↓` | 0.6322 | **0.6231** | -0.91 pp |

## 2. `test_extreme` (Extreme-Stress, N=1000)

| Metric | V0 (VerbalTS-Qwen3) | Champion (V3.1 smooth_out) | Delta |
| :--- | :---: | :---: | :---: |
| `CTTP ↑` | 34.88 | **44.81** | +9.93 |
| `J-FTSD ↓` | **0.9122** | 0.9409 | +0.0287 |
| `FID ↓` | **0.3636** | 0.4447 | +0.0811 |
| `ACCR-All ↑` | 0.3820 | **0.5061** | +12.41 pp |
| `Extreme-Hit ↑` | 0.2878 | **0.8173** | +52.95 pp |
| `Sub-Compliance ↑` | 0.6377 | **0.7453** | +10.76 pp |
| `Double-Peak-Recall ↑` | 0.1698 | **0.3116** | +14.18 pp |
| `False-Trigger-Rate ↓` | 0.7849 | **0.7746** | -1.03 pp |
