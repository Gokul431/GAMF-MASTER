# Table 4.11 Predicting the trust-use gap

Source: Stack Overflow Developer Survey (SO2025), professional developers. Out-of-fold, GroupKFold by country, country-cluster bootstrap CI.

| data_label | feature_set | model | oof_R2 | oof_RMSE | oof_MAE | n | n_countries | R2_ci_low | R2_ci_high |
|---|---|---|---|---|---|---|---|---|---|
| SO2025 | primary | LightGBM | 0.105 | 0.319 | 0.252 | 25690 | 167.000 | 0.079 | 0.122 |
| SO2025 | primary | Ridge | 0.127 | 0.315 | 0.252 | 25690 | 167.000 | 0.093 | 0.149 |
| SO2025 | primary | Mean | -0.000 | 0.337 | 0.263 | 25690 | 167.000 |  |  |
| SO2025 | primary | LightGBM - Ridge | -0.022 |  |  | 25690 |  | -0.028 | -0.013 |
| SO2025 | exploratory | LightGBM | 0.255 | 0.291 | 0.224 | 25690 | 167.000 | 0.224 | 0.277 |
| SO2025 | exploratory | Ridge | 0.259 | 0.290 | 0.225 | 25690 | 167.000 | 0.224 | 0.283 |
| SO2025 | exploratory | Mean | -0.000 | 0.337 | 0.263 | 25690 | 167.000 |  |  |
| SO2025 | exploratory | LightGBM - Ridge | -0.004 |  |  | 25690 |  | -0.008 | 0.002 |
