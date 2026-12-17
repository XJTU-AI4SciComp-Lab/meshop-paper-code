"""Evaluate the trained Burgers FNO on the second-harmonic OOD set."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def scalar_from_mat(path: Path, name: str) -> float | None:
    try:
        values = sio.loadmat(path, variable_names=[name])
    except (NotImplementedError, OSError, ValueError):
        return None
    if name not in values:
        return None
    return float(np.asarray(values[name]).reshape(-1)[0])


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))

    from src.training.train_burgers_fno import (
        BurgersScoreDataset,
        FNO2dScoreRegressor,
        evaluate,
        load_dataset,
        make_loader,
        measure_inference_time,
        per_sample_metrics,
        periodic_interpolate_u0,
        reconstruct_u0_at_points,
        reconstruct_u0_on_discrete_grid,
        safe_torch_load,
        score_to_generation_numpy,
    )

    data_path = args.data or (
        root / "data" / "burgers_ood" /
        "burgers_ood_second_harmonic_100.mat"
    )
    checkpoint_dir = args.checkpoint_dir or (
        root / "result" / "operators" / "burgers" / "fno" / "b3000_mse"
    )
    out_dir = args.out_dir or (
        checkpoint_dir / "ood_second_harmonic"
    )
    checkpoint_path = checkpoint_dir / "final_fno_score_model.pt"
    id_prediction_path = checkpoint_dir / "predictions.mat"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        torch.cuda.set_device(device)

    checkpoint = safe_torch_load(checkpoint_path, device)
    data = load_dataset(data_path)
    n_samples = data.completed_samples
    if n_samples != 100:
        raise ValueError(f"Expected 100 complete OOD samples, found {n_samples}.")

    model = FNO2dScoreRegressor(**dict(checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    training_args = dict(checkpoint.get("arguments", {}))
    nx_input = int(training_args.get("nx_input", 256))
    max_score = int(training_args.get("max_score", 12))
    threshold = float(training_args.get("generation_threshold", 0.50))
    use_bf16 = bool(training_args.get("bf16_amp", False)) and device.type == "cuda"

    u_mean = float(checkpoint["u_mean"])
    u_std = float(checkpoint["u_std"])
    forcing_mean = scalar_from_mat(id_prediction_path, "forcing_mean")
    forcing_std = scalar_from_mat(id_prediction_path, "forcing_std")
    if forcing_mean is None or forcing_std is None:
        raise KeyError(
            "Training forcing_mean/forcing_std are missing from the ID predictions.mat."
        )

    x_input, u0_discrete = reconstruct_u0_on_discrete_grid(
        data, nx_input=nx_input, xmin=-1.0, xmax=1.0
    )
    u0_query = reconstruct_u0_at_points(data, data.query_x)
    forcing_query = np.ascontiguousarray(data.forcing_input, dtype=np.float32)
    forcing_discrete = periodic_interpolate_u0(
        forcing_query, data.query_x, x_input, xmin=-1.0, xmax=1.0
    )
    indices = np.arange(n_samples, dtype=np.int64)
    dataset = BurgersScoreDataset(
        u0_query,
        forcing_query,
        data.target,
        indices,
        data.query_x,
        data.query_t,
        u_mean,
        u_std,
        forcing_mean,
        forcing_std,
    )
    loader = make_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        device=device,
        seed=0,
    )

    criterion = torch.nn.MSELoss()
    test_loss, metrics, predictions, order = evaluate(
        model,
        loader,
        criterion,
        device,
        max_score,
        threshold,
        use_bf16,
        True,
    )
    if predictions is None or order is None:
        raise RuntimeError("OOD predictions were not collected.")

    timing = measure_inference_time(
        model,
        dataset,
        device,
        args.batch_size,
        0,
        use_bf16,
        3,
    )
    target = np.ascontiguousarray(data.target[order], dtype=np.float32)
    pred_generation = score_to_generation_numpy(
        predictions, max_score=max_score, threshold=threshold
    )
    target_generation = score_to_generation_numpy(
        target, max_score=max_score, threshold=threshold
    )
    sample_metrics = per_sample_metrics(
        predictions, target, max_score, threshold
    )

    inference_total = float(timing["total_test_inference_time_sec"])
    training_time = float(checkpoint.get("training_time_sec", 0.0))
    prediction_path = out_dir / "predictions.mat"
    sio.savemat(
        prediction_path,
        {
            "pred_score": np.transpose(predictions, (1, 2, 0)),
            "target_score_test": np.transpose(target, (1, 2, 0)),
            "pred_generation": np.transpose(pred_generation, (1, 2, 0)),
            "target_generation": np.transpose(target_generation, (1, 2, 0)),
            "pred_generation_ceil": np.transpose(pred_generation, (1, 2, 0)),
            "U0_test": u0_discrete[order].T,
            "F_test": forcing_discrete[order].T,
            "x_input": x_input.reshape(-1, 1),
            "query_x": data.query_x.reshape(-1, 1),
            "query_t": data.query_t.reshape(-1, 1),
            "ic_coefficients_test": data.ic_coefficients[order].T,
            "params_test": data.ic_coefficients[order],
            "grf_modes": data.grf_modes.reshape(-1, 1),
            "grf_spectral_std": data.grf_spectral_std.reshape(-1, 1),
            "original_indices": (order + 1).reshape(-1, 1),
            "source_attempt_id_test": data.source_attempt_id[order].reshape(-1, 1),
            "max_score": np.asarray([[max_score]], dtype=np.int32),
            "generation_threshold": np.asarray([[threshold]], dtype=np.float64),
            "u_mean": np.asarray([[u_mean]], dtype=np.float64),
            "u_std": np.asarray([[u_std]], dtype=np.float64),
            "forcing_mean": np.asarray([[forcing_mean]], dtype=np.float64),
            "forcing_std": np.asarray([[forcing_std]], dtype=np.float64),
            "test_inference_time_sec": np.asarray([[inference_total]], dtype=np.float64),
            "training_time_sec": np.asarray([[training_time]], dtype=np.float64),
            "ood_second_harmonic_amplitude_range": np.asarray(
                [[0.5, 1.5]], dtype=np.float64
            ),
        },
        do_compression=True,
    )

    report = {
        "problem": "burgers",
        "evaluation": "second_harmonic_ood",
        "samples": n_samples,
        "test_mse": float(test_loss),
        "test_metrics": metrics,
        "timing": timing,
        "checkpoint": str(checkpoint_path),
        "data": str(data_path),
        "normalization": "reused from the ID training/export",
    }
    (out_dir / "ood_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    keys = list(sample_metrics.keys())
    with (out_dir / "per_sample_ood_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *keys])
        for i in range(n_samples):
            writer.writerow([i + 1, *[float(sample_metrics[k][i]) for k in keys]])

    print(f"OOD data       : {data_path}")
    print(f"checkpoint     : {checkpoint_path}")
    print(f"predictions    : {prediction_path}")
    print(f"samples        : {n_samples}")
    print(f"MAE / RMSE     : {metrics['mae']:.6f} / {metrics['rmse']:.6f}")
    print(f"within 1       : {metrics['within_1']:.6f}")


if __name__ == "__main__":
    main()
