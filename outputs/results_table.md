# Synth-EX results (VerbalTS V0 / Plugin V1 / Plugin V2)

Source JSON: `verbalts_host/`, `verbalts_plus_plugin/`, `verbalts_plus_plugin_v2/`.
Bold = best of the three on that split.

| 测试集 | 版本 | CTTP ↑ | J-FTSD ↓ | ACCR-All ↑ | ACCR-Seg ↑ |
|--------|------|--------:|---------:|-----------:|-----------:|
| test_id | VerbalTS V0 | 33.11 | 0.765 | 0.390 | 0.203 |
| test_id | + Plugin V1（固定窗+软寻址） | **41.39** | **0.650** | 0.444 | 0.286 |
| test_id | + Plugin V2（SBD/SEE +硬寻址） | 41.31 | **0.650** | **0.446** | **0.294** |
| test_extreme | VerbalTS V0 | 32.49 | 1.104 | 0.344 | 0.150 |
| test_extreme | + Plugin V1 | 39.55 | **0.987** | 0.399 | **0.242** |
| test_extreme | + Plugin V2（SBD/SEE +硬寻址） | **39.67** | 0.998 | **0.404** | 0.233 |
| test_morph_sub | VerbalTS V0 | 25.82 | 0.899 | 0.405 | 0.173 |
| test_morph_sub | + Plugin V1 | 35.18 | 0.811 | 0.469 | 0.291 |
| test_morph_sub | + Plugin V2（SBD/SEE +硬寻址） | **36.17** | **0.806** | **0.475** | **0.299** |
| test_cf | VerbalTS V0 | 23.33 | 0.911 | 0.393 | 0.226 |
| test_cf | + Plugin V1 | 29.04 | 0.845 | 0.445 | 0.339 |
| test_cf | + Plugin V2（SBD/SEE +硬寻址） | **29.93** | **0.839** | **0.452** | **0.353** |

| 测试集 | 版本 | Extreme-Hit ↑ | Sub-Compliance ↑ | Double-Peak-Recall ↑ | False-Trigger-Rate ↓ | FID ↓ |
|--------|------|-------------:|-----------------:|---------------------:|---------------------:|------:|
| test_id | VerbalTS V0 | 0.396 | 0.697 | 0.176 | 0.783 | 0.392 |
| test_id | + Plugin V1 | 0.413 | **0.857** | 0.348 | **0.776** | **0.356** |
| test_id | + Plugin V2 | **0.464** | 0.840 | **0.375** | 0.776 | 0.356 |
| test_extreme | VerbalTS V0 | 0.378 | 0.591 | 0.179 | 0.913 | 0.545 |
| test_extreme | + Plugin V1 | 0.421 | **0.719** | 0.379 | **0.907** | **0.508** |
| test_extreme | + Plugin V2 | **0.493** | 0.679 | **0.384** | 0.908 | 0.510 |
| test_morph_sub | VerbalTS V0 | — | 0.737 | 0.131 | **0.805** | 0.372 |
| test_morph_sub | + Plugin V1 | — | 0.869 | 0.372 | **0.805** | **0.356** |
| test_morph_sub | + Plugin V2 | — | **0.888** | **0.406** | 0.810 | 0.362 |
| test_cf | VerbalTS V0 | 0.332 | 0.738 | 0.144 | 0.759 | 0.341 |
| test_cf | + Plugin V1 | 0.336 | **0.906** | 0.556 | 0.743 | **0.313** |
| test_cf | + Plugin V2 | **0.432** | 0.898 | **0.596** | **0.740** | 0.314 |
