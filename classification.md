# Classification report

Each table shows test performance by drought severity. Support counts observations with that true label.

## Random Forest

| Severity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No Stress (None) | 0.8337 | 0.9933 | 0.9065 | 16,680 |
| Abnormally Dry (D0) | 0.2430 | 0.0124 | 0.0236 | 2,096 |
| Moderate Drought (D1) | 0.3415 | 0.0284 | 0.0524 | 987 |
| Severe Drought (D2) | 0.0412 | 0.0114 | 0.0179 | 350 |
| Extreme Drought (D3) | 0.0000 | 0.0000 | 0.0000 | 71 |
| Exceptional Drought (D4) | 0.0000 | 0.0000 | 0.0000 | 16 |

## LSTM

| Severity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No Stress (None) | 0.9480 | 0.7132 | 0.8140 | 16,680 |
| Abnormally Dry (D0) | 0.1875 | 0.2901 | 0.2278 | 2,096 |
| Moderate Drought (D1) | 0.1016 | 0.1327 | 0.1151 | 987 |
| Severe Drought (D2) | 0.0834 | 0.2343 | 0.1230 | 350 |
| Extreme Drought (D3) | 0.0173 | 0.3803 | 0.0331 | 71 |
| Exceptional Drought (D4) | 0.0000 | 0.0000 | 0.0000 | 16 |

## BiLSTM

| Severity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No Stress (None) | 0.9448 | 0.7203 | 0.8174 | 16,680 |
| Abnormally Dry (D0) | 0.1967 | 0.2185 | 0.2071 | 2,096 |
| Moderate Drought (D1) | 0.0835 | 0.1266 | 0.1006 | 987 |
| Severe Drought (D2) | 0.0745 | 0.2286 | 0.1124 | 350 |
| Extreme Drought (D3) | 0.0146 | 0.3380 | 0.0280 | 71 |
| Exceptional Drought (D4) | 0.0000 | 0.0000 | 0.0000 | 16 |

## BiLSTM + attention

| Severity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No Stress (None) | 0.9490 | 0.6820 | 0.7936 | 16,680 |
| Abnormally Dry (D0) | 0.1779 | 0.2548 | 0.2095 | 2,096 |
| Moderate Drought (D1) | 0.0888 | 0.1145 | 0.1000 | 987 |
| Severe Drought (D2) | 0.0761 | 0.3686 | 0.1261 | 350 |
| Extreme Drought (D3) | 0.0301 | 0.3662 | 0.0557 | 71 |
| Exceptional Drought (D4) | 0.0000 | 0.0000 | 0.0000 | 16 |

## Residual BiLSTM + attention

| Severity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No Stress (None) | 0.9496 | 0.6792 | 0.7920 | 16,680 |
| Abnormally Dry (D0) | 0.1668 | 0.2987 | 0.2141 | 2,096 |
| Moderate Drought (D1) | 0.1221 | 0.1348 | 0.1281 | 987 |
| Severe Drought (D2) | 0.0432 | 0.1429 | 0.0664 | 350 |
| Extreme Drought (D3) | 0.0239 | 0.3662 | 0.0448 | 71 |
| Exceptional Drought (D4) | 0.0000 | 0.0000 | 0.0000 | 16 |
