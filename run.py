"""Compare waveform representations for age regression on PTB-XL."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
SEED = 8305
LAGS = (2, 5, 10, 20, 40, 60, 80, 100, 120)


def load_data(root, demo):
    if demo:
        rng = np.random.default_rng(SEED)
        folds = np.repeat(np.arange(1, 11), 16)
        n = len(folds)
        age = rng.uniform(18, 89, n)
        time = np.arange(1000) / 100
        freq = 0.8 + age / 70
        phase = rng.uniform(0, 6.28, (n, 8, 1))
        x = np.sin(2 * np.pi * freq[:, None, None] * time + phase)
        x += rng.normal(0, 0.2, x.shape)
        meta = pd.DataFrame(dict(ecg_id=np.arange(n), patient_id=np.arange(n),
                                 strat_fold=folds, age=age))
        return x.astype("float32"), meta, {"source_records": n, "retained_records": n}

    import wfdb
    metadata = pd.read_csv(root / "ptbxl_database.csv")
    ages = pd.to_numeric(metadata["age"], errors="coerce")
    eligible = ages.between(18, 89)
    meta = metadata.loc[eligible].reset_index(drop=True)
    if (meta[["ecg_id", "patient_id", "strat_fold"]].isna().any().any()
            or not meta.strat_fold.isin(range(1, 11)).all()):
        raise ValueError("Eligible metadata contain missing identifiers or invalid folds.")
    x = np.empty((len(meta), len(LEADS), 1000), dtype=np.float32)
    for i, filename in enumerate(meta.filename_lr):
        record = wfdb.rdrecord(str(root / filename))
        names = [name.upper() for name in record.sig_name]
        if record.fs != 100 or record.sig_len != 1000 or not set(LEADS) <= set(names):
            raise ValueError(f"Unexpected sampling rate, length or lead names in {filename}")
        idx = [names.index(lead) for lead in LEADS]
        if any(record.units[j].lower() != "mv" for j in idx):
            raise ValueError(f"Unexpected signal units in {filename}")
        x[i] = record.p_signal[:, idx].T
    valid = np.isfinite(x).all(axis=(1, 2))
    counts = dict(source_records=len(metadata), source_patients=metadata.patient_id.nunique(),
                  missing_age=int(ages.isna().sum()),
                  age_outside_range=int((ages.notna() & ~eligible).sum()),
                  nonfinite_waveforms=int((~valid).sum()), retained_records=int(valid.sum()))
    return x[valid], meta.loc[valid].reset_index(drop=True), counts


def splits(meta):
    if not meta.ecg_id.is_unique:
        raise ValueError("ECG identifiers are repeated.")
    masks = [meta.strat_fold.isin(range(1, 9)), meta.strat_fold.eq(9), meta.strat_fold.eq(10)]
    patients = [set(meta.loc[mask, "patient_id"]) for mask in masks]
    if not all(patients) or any(patients[i] & patients[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("A split is empty or contains a patient shared with another split.")
    return [mask.to_numpy() for mask in masks]


def features(x):
    shape = (len(x), len(LEADS) * 5)
    summary = np.empty(shape)
    temporal = np.empty((len(x), len(LEADS) * len(LAGS)))
    for start in range(0, len(x), 256):
        block = x[start:start + 256]
        q10, q25, q50, q75, q90 = np.quantile(block, [0.1, 0.25, 0.5, 0.75, 0.9], axis=2)
        summary[start:start + len(block)] = np.concatenate(
            [block.std(axis=2), q75 - q25, q10, q50, q90], axis=1)
        centered = block - block.mean(axis=2, keepdims=True)
        variance = (centered ** 2).mean(axis=2)
        acf = []
        for lag in LAGS:
            product = (centered[:, :, :-lag] * centered[:, :, lag:]).mean(axis=2)
            acf.append(np.divide(product, variance, out=np.zeros_like(product),
                                 where=variance > 0))
        temporal[start:start + len(block)] = np.concatenate(acf, axis=1)
    return summary, np.column_stack((summary, temporal))


def fit_ridge(x, age, train, val, test):
    fits = []
    for alpha in (0.001, 0.01, 0.1, 1, 10, 100, 1000):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x[train], age[train])
        mae = np.abs(model.predict(x[val]) - age[val]).mean()
        fits.append((mae, alpha, model))
    mae, alpha, model = min(fits, key=lambda item: item[0])
    return model.predict(x[test]), dict(validation_mae=float(mae), alpha=alpha)


def fit_cnn(x, age, train, val, test, epochs):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    signal = x[train]
    mean = signal.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)[:, None]
    sd = signal.std(axis=(0, 2), dtype=np.float64).astype(np.float32)[:, None]
    del signal
    sd[sd == 0] = 1
    center = float(age[train].mean())

    def loader(mask, shuffle=False):
        predictors = torch.from_numpy((x[mask] - mean) / sd)
        target = torch.as_tensor(age[mask] - center, dtype=torch.float32)
        return DataLoader(TensorDataset(predictors, target), batch_size=128, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(SEED))

    train_batches, val_batches = loader(train, True), loader(val)
    model = nn.Sequential(
        nn.Conv1d(8, 16, 15, stride=2, padding=7), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(16, 32, 11, padding=5), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(32, 64, 9, padding=4), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        nn.Flatten(), nn.Linear(64, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_mae, best_epoch = float("inf"), 0
    loss = nn.L1Loss()

    def predict(batches):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(data).flatten() for data, _ in batches]).numpy() + center

    for epoch in range(1, epochs + 1):
        model.train()
        for data, target in train_batches:
            optimizer.zero_grad()
            loss(model(data).flatten(), target).backward()
            optimizer.step()
        mae = np.abs(predict(val_batches) - age[val]).mean()
        print(f"Epoch {epoch:02d}   validation MAE {mae:.3f}", flush=True)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    if not best_epoch:
        raise RuntimeError("CNN training produced no finite validation MAE.")
    model.load_state_dict(best)
    return predict(loader(test)), dict(validation_mae=float(best_mae), epoch=best_epoch)


def paired_interval(difference, patients):
    _, group = np.unique(patients, return_inverse=True)
    sums = np.bincount(group, weights=difference)
    counts = np.bincount(group)
    rng = np.random.default_rng(SEED)
    estimates = np.empty(2000)
    for i in range(len(estimates)):
        draw = rng.integers(0, len(sums), len(sums))
        estimates[i] = sums[draw].sum() / counts[draw].sum()
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Folder with ptbxl_database.csv and records100/")
    source.add_argument("--demo", action="store_true", help="Run using simulated waveforms")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--ridge-only", action="store_true", help="Run both ridge models without PyTorch")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    output = args.output or Path("demo_results" if args.demo else "results")
    x, meta, counts = load_data(args.data, args.demo)
    train, val, test = splits(meta)
    age = meta.age.to_numpy(dtype=float)
    counts["splits"] = {
        name: dict(records=int(mask.sum()), patients=meta.loc[mask, "patient_id"].nunique())
        for name, mask in zip(("train", "validation", "test"), (train, val, test))
    }
    print(json.dumps(counts, indent=2), flush=True)
    summary, temporal = features(x)
    predictions = {
        "summary_ridge": fit_ridge(summary, age, train, val, test),
        "temporal_ridge": fit_ridge(temporal, age, train, val, test),
    }
    if not args.ridge_only:
        predictions["waveform_cnn"] = fit_cnn(x, age, train, val, test, args.epochs)

    output.mkdir(parents=True, exist_ok=True)
    held_out = meta.loc[test, ["ecg_id", "patient_id", "age"]].copy()
    metrics = []
    base_abs_error = np.abs(predictions["summary_ridge"][0] - age[test])
    fig, axes = plt.subplots(1, len(predictions), squeeze=False, sharex=True, sharey=True,
                             figsize=(3.7 * len(predictions), 3.4), layout="constrained")
    for ax, (name, (estimate, tuning)) in zip(axes[0], predictions.items()):
        err = estimate - age[test]
        diff = np.abs(err) - base_abs_error
        lo, hi = paired_interval(diff, held_out.patient_id.to_numpy())
        metrics.append(dict(model=name, mae=np.abs(err).mean(), rmse=np.sqrt((err**2).mean()),
                            mae_difference=diff.mean(), ci_low=lo, ci_high=hi, **tuning))
        held_out[name] = estimate
        ax.scatter(age[test], err, s=5, alpha=0.2)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set(title=name.replace("_", " "), xlabel="Recorded age (years)")
    axes[0, 0].set_ylabel("Predicted minus recorded age (years)")
    if args.demo:
        fig.suptitle("Synthetic demo")
    fig.savefig(output / "residuals.png", dpi=180)
    plt.close(fig)
    # Reference error: always predict the mean training age.
    mean_mae = float(np.abs(age[train].mean() - age[test]).mean())

    # Error by recorded-age band, all models on the same test ECGs.
    bands = pd.cut(held_out.age, [18, 40, 60, 80, 90], right=False,
                   labels=["18-39", "40-59", "60-79", "80-89"])
    rows = []
    for name in predictions:
        err = held_out[name] - held_out.age
        for band, e in err.groupby(bands, observed=True):
            rows.append(dict(model=name, age_band=band, n=len(e),
                             mae=e.abs().mean(), mean_signed_error=e.mean()))
    pd.DataFrame(rows).to_csv(output / "age_bands.csv", index=False)

    # Secondary paired comparison: CNN versus temporal ridge (negative favors the CNN).
    secondary = {}
    if "waveform_cnn" in predictions:
        diff = (np.abs(held_out.waveform_cnn - held_out.age)
                - np.abs(held_out.temporal_ridge - held_out.age)).to_numpy()
        secondary = dict(mae_difference=float(diff.mean()),
                         ci95=paired_interval(diff, held_out.patient_id.to_numpy()))

    table = pd.DataFrame(metrics)
    table.to_csv(output / "metrics.csv", index=False)
    held_out.to_csv(output / "predictions.csv", index=False)
    packages = ["numpy", "pandas", "scikit-learn", "matplotlib"]
    if not args.demo:
        packages.append("wfdb")
    if not args.ridge_only:
        packages.append("torch")
    info = dict(dataset="synthetic demo" if args.demo else "PTB-XL v1.0.3",
                seed=SEED, mean_age_baseline_mae=mean_mae,
                cnn_minus_temporal=secondary, leads=LEADS, lags_samples=LAGS, cohort=counts,
                packages={name: importlib.metadata.version(name) for name in packages})
    (output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
