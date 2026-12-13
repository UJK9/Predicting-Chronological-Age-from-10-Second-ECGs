# STAT 8305 final project · PTB-XL ECG age regression

## Project files

| File | Purpose |
|---|---|
| `run.py` | Load ECGs, split by patient, fit and compare the models, and save results |
| `requirements.txt` | Tested scientific Python package versions |

## Run a demo

Use Python 3.12. On macOS or Linux, open a terminal in this folder and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --demo --ridge-only
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv`
and use `.\.venv\Scripts\python.exe` in place of `python`.

`requirements.txt` includes PyTorch 2.2.2. To check the CNN on simulated data:

```bash
python run.py --demo --epochs 2
```

The synthetic demo encodes age in wave frequency, so its results only test the pipeline.

## Run PTB-XL v1.0.3

Download and extract the ZIP from the [official dataset page](https://www.physionet.org/content/ptb-xl/1.0.3/).
The data path must point to the folder that directly contains
`ptbxl_database.csv` and `records100/`. If you already have the AWS CLI, you can
download only the needed files:

```bash
aws s3 sync --no-sign-request s3://physionet-open/ptb-xl/1.0.3/ data/ptbxl \
  --exclude "*" --include "ptbxl_database.csv" --include "records100/*"
python run.py --data data/ptbxl
```

Use the same Python command after a ZIP download, adjusting the path. By default
the CNN runs for up to 60 epochs on CPU, with validation-based checkpoint selection
and early stopping. Use `--ridge-only` for the faster two-model analysis.
Signal loading can take time and uses several GB of RAM for a full run.
Keep real runs and demos in separate output folders. Use `--output` to name a new run.

| Output | How to read it |
|---|---|
| `metrics.csv` | Held-out MAE and RMSE, validation-selected settings, and a 95% paired patient-bootstrap interval for the MAE difference from summary ridge |
| `predictions.csv` | Same held-out ECGs for all models, with recorded age and predictions |
| `residuals.png` | Predicted minus recorded age versus recorded age |
| `age_bands.csv` | Count, MAE and mean signed error by age band and model |
| `run_info.json` | Cohort and split counts, settings, package versions, mean-age baseline MAE, and CNN versus temporal ridge interval |

Metrics give each ECG equal weight. The bootstrap resamples patients and retains all
their ECGs. A negative MAE difference favors the compared model. The interval is
conditional on the fitted models. Keep fold 10 for the final comparison and make
model choices using the training and validation folds.

Dataset citation: Wagner et al. (2022), *PTB-XL, a large publicly available
electrocardiography dataset* (v1.0.3), PhysioNet.
[https://doi.org/10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45)
