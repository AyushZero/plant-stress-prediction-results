# Plant stress prediction

**Final evaluation on 200 U.S. counties**  
Aditi Singh, Ayush Singh and Vardaan Srivastava

The LSTM achieved the highest macro F1 (0.2188). Random Forest led on accuracy (82.31%), just below the 82.57% a classifier would achieve by always predicting no stress. The residual model scored 0.2076 on macro F1 and missed all 16 exceptional drought cases.

## Study design

The models use 16 days of weather and soil inputs (49 features per day) to predict drought severity seven days ahead. The six labels range from no stress to exceptional drought. County drought severity serves as a proxy for plant stress.

The lightweight run produced 176,800 training sequences, 20,200 validation sequences and 20,200 test sequences from the [U.S. drought dataset](https://www.kaggle.com/datasets/cdminix/us-drought-meteorological-data). These findings apply to the sampled counties.

## Test results

Macro F1 gives each class equal weight. The last column counts predictions within one severity level of the true label.

| Model | Accuracy | Macro F1 | Weighted F1 | Within one level |
|---|---:|---:|---:|---:|
| [Random Forest](results/metrics_random_forest.json) | 82.31% | 0.1667 | 0.7539 | 92.96% |
| [LSTM](results/metrics_lstm.json) | 63.09% | 0.2188 | 0.7036 | 81.85% |
| [BiLSTM](results/metrics_bilstm.json) | 62.88% | 0.2109 | 0.7034 | 78.43% |
| [BiLSTM + attention](results/metrics_bilstm_attention.json) | 60.28% | 0.2141 | 0.6843 | 78.48% |
| [Residual BiLSTM + attention](results/metrics_residual_bilstm_attention.json) | 60.22% | 0.2076 | 0.6837 | 81.12% |

[Download the comparison CSV](results/model_comparison.csv) · [Read the classification report](classification.md)

## Residual BiLSTM with temporal attention

The model correctly identified 26 of 71 extreme drought cases (D3), but only 2.39% of its D3 predictions were correct. That false alarm burden and the small number of D4 observations limit confidence in severe drought alerts.

![Test confusion matrix](figures/confusion_matrix_residual_bilstm_attention.png)

### Training and validation

![Training curves](figures/training_curves_residual_bilstm_attention.png)

## Additional figures and run artifacts

![Five-model Macro F1 comparison](figures/model_comparison_macro_f1.png)

- **Confusion matrices:** [LSTM](figures/confusion_matrix_lstm.png) · [BiLSTM](figures/confusion_matrix_bilstm.png) · [BiLSTM + attention](figures/confusion_matrix_bilstm_attention.png) · [Residual BiLSTM + attention](figures/confusion_matrix_residual_bilstm_attention.png)
- **Training curves:** [LSTM](figures/training_curves_lstm.png) · [BiLSTM](figures/training_curves_bilstm.png) · [BiLSTM + attention](figures/training_curves_bilstm_attention.png) · [Residual BiLSTM + attention](figures/training_curves_residual_bilstm_attention.png)
- **Training histories:** [LSTM](results/history_lstm.json) · [BiLSTM](results/history_bilstm.json) · [BiLSTM + attention](results/history_bilstm_attention.json) · [Residual BiLSTM + attention](results/history_residual_bilstm_attention.json)
- **Dataset metadata:** [49 feature columns](results/feature_cols.json) · [inspection report](results/inspection_report.json) (actual CSV date ranges are `2000-01-01`–`2016-12-31`, `2017-01-01`–`2018-12-31`, and `2019-01-01`–`2020-12-31`; the static split label strings in `data_inspection.py` reflect an older naming convention)

## Code and repository layout

```text
configs/       full.yaml and lite.yaml experiment configs (results above use lite.yaml)
data/          Dataset citation and download instructions (raw CSVs and .npy arrays are ignored)
figures/       Confusion matrices, training curves, and 5-model Macro F1 comparison chart
notebooks/     01_full_scale_experiment.ipynb, 02_lightweight_experiment.ipynb, plant_stress_colab.ipynb
results/       Test metrics JSON, 5-model comparison CSV, training histories, dataset metadata
scripts/       prepare_data.py, train.py, evaluate.py, explain.py
src/           plant_stress Python package (preprocessing, sequences, models, training, evaluation, XAI)
tests/         Unit tests (pytest)
```

Note: SHAP / temporal attention outputs (`scripts/explain.py`) were not generated in the 200-county CPU run above.

## Quick start

```bash
pip install -r requirements.txt
pip install -e .
python -m pytest tests/ -v
```

To reproduce the 200-county run after configuring Kaggle credentials (see [data/README.md](data/README.md)):

```bash
python scripts/prepare_data.py --config configs/lite.yaml --download
python scripts/train.py --config configs/lite.yaml --all-models
python scripts/evaluate.py --config configs/lite.yaml --model residual_bilstm_attention
python scripts/explain.py --config configs/lite.yaml --model residual_bilstm_attention
```

`notebooks/plant_stress_colab.ipynb` clones this repository directly for GPU execution on Google Colab. Raw data, processed `.npy` arrays, and model checkpoints (`.pt`, `.pkl`) are excluded via `.gitignore`.
