#!/usr/bin/env python3
"""Controlled Player Trajectory comparison with train-prefix-only normalization.

This supplementary experiment uses reconstructed game-disjoint data, not a
verified recreation of the original released split. Run on CUDA with the
existing trajectory_fast.py and the reference KRNO implementation available.

Set PROJECT (upstream/native source root), BASE (trajectory_protocol), OUT
(fresh experiment directory), and the required dependency search paths.
Use 'smoke' before training and 'summary' to inspect completed runs.
"""
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

BASE = Path(os.environ["BASE"]).resolve()
OUT = Path(os.environ["OUT"]).resolve()
PROJECT = Path(os.environ["PROJECT"]).resolve()
DATA = BASE / "reconstructed_data"
NATIVE = PROJECT / "experiments/scripts/irregular_time_series/krno"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["BASE"] = str(BASE)
os.chdir(NATIVE)
for parent in reversed((NATIVE, NATIVE.parent, PROJECT / "krno",
                        PROJECT / "experiments", PROJECT)):
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))

SEEDS = (2021, 2023, 2025, 2027)
EPOCHS = 10
TRAIN_CAP = 3072
ACCUM = 8
PATIENCE = 5
DEVICE = torch.device("cuda:0")
assert torch.cuda.is_available(), "CUDA is required"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def save_pt(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


provenance = json.loads((DATA / "game_split_manifest.json").read_text())
for split in ("train", "test"):
    assert digest(DATA / f"{split}.npy") == provenance[f"{split}_sha256"]
train_games = set(provenance["train_games"])
test_games = set(provenance["test_games"])
assert not train_games.intersection(test_games)
print("GAME OVERLAP: 0")
print("ORIGINAL SPLIT VERIFIED:", provenance["original_split_verified"])

# Load only the researcher-provided, checksum-verified trajectory files.
def read_trajectories(path):
    items = [np.asarray(a, dtype=np.float64)
             for a in np.load(path, allow_pickle=True)]
    for a in items:
        assert a.ndim == 2 and a.shape[1] == 2
        assert np.isfinite(a).all()
    return items


train_raw = read_trajectories(DATA / "train.npy")
test_raw = read_trajectories(DATA / "test.npy")
cuts = [int(0.9 * len(a)) for a in train_raw]

# Only pre-validation training prefixes are used to fit the scaler.
fit = np.concatenate([a[:cut] for a, cut in zip(train_raw, cuts)], axis=0)
mean = fit.mean(axis=0)
std = fit.std(axis=0).clip(min=1e-8)
train_pairs, val_pairs, test_pairs = [], [], []
for i, a in enumerate(train_raw):
    cut = cuts[i]
    train_pairs.extend((i, j) for j in range(30, cut - 15 + 1, 2))
    val_pairs.extend((i, j) for j in range(cut, len(a) - 15 + 1, 15))
for i, a in enumerate(test_raw):
    test_pairs.extend((i, j) for j in range(50, 300 - 30, 50)
                      if j + 30 <= len(a))
assert train_pairs and val_pairs and test_pairs
assert all(j + 15 <= cuts[i] for i, j in train_pairs)
assert all(j >= cuts[i] for i, j in val_pairs)
ids = np.sort(np.random.default_rng(2026).choice(
    len(train_pairs), min(TRAIN_CAP, len(train_pairs)), replace=False))
train_pairs = [train_pairs[int(i)] for i in ids]


class Windows(Dataset):
    def __init__(self, series, pairs, horizon):
        self.series = series
        self.pairs = pairs
        self.horizon = horizon

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        i, j = self.pairs[index]
        a = self.series[i]
        x = (a[j - 30:j] - mean) / std
        y = (a[j:j + self.horizon] - mean) / std
        return (torch.tensor(x, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32))


train_ds = Windows(train_raw, train_pairs, 15)
val_ds = Windows(train_raw, val_pairs, 15)
test_ds = Windows(test_raw, test_pairs, 30)
std_gpu = torch.tensor(std, dtype=torch.float32, device=DEVICE)
shift_path = BASE / "trajectory_fast.py"
krno_path = PROJECT / "experiments/models/KRNO.py"
shift = load_module("existing_shift", shift_path)
reference = load_module("reference_krno", krno_path)
shift.install_mc()

# Obtain only the native regular time coordinates; the native loader's
# coordinate values and its normalization statistics are not used.
native = shift.parse_traj_regular(SimpleNamespace(
    root_path=str(DATA), seq_len=30, pred_len=15, jumps=2,
    val_jumps=15, test_jumps=15, num_workers=0))
native_train = native["train_dataloader"].dataset
sample = native_train[0]
ti = torch.as_tensor(sample["observed_tp"]).float().reshape(1, 30).to(DEVICE)
to = torch.as_tensor(sample["tp_to_predict"]).float().reshape(1, 15).to(DEVICE)
del native, native_train, sample

protocol = {
    "original_split_verified": provenance["original_split_verified"],
    "normalization": "training_prefix_only",
    "seeds": list(SEEDS), "train_cap": TRAIN_CAP, "epochs": EPOCHS,
    "train_windows": len(train_ds), "validation_windows": len(val_ds),
    "test_windows": len(test_ds), "mean": mean.tolist(), "std": std.tolist(),
    "train_sha256": provenance["train_sha256"], "test_sha256": provenance["test_sha256"],
    "shift_source": digest(shift_path), "krno_source": digest(krno_path),
    "launcher_source": digest(Path(__file__).resolve()),
    "objective": "shared_point_mse",
}
protocol_path = OUT / "protocol.json"
if protocol_path.exists():
    assert json.loads(protocol_path.read_text()) == protocol
else:
    save_json(protocol_path, protocol)
print("LEAKAGE AUDIT: PASSED")
print("TRAIN-VALIDATION TARGET SEPARATION: PASSED")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_model(name, seed):
    seed_all(seed)
    if name == "SHIFT":
        model, _ = shift.new_model(seed, 2)
        return model
    cfg = SimpleNamespace(
        task_name="long_term_forecast", seq_len=30, pred_len=15,
        num_channels=2, use_revin=True, revin_affine=True,
        lifting_channels=128, width=32, n_integral_layers=3,
        hidden_units=64, n_hidden_layers=3, include_affine=True,
        affine_in_first_layer=False)
    model = reference.Model(cfg).float().to(DEVICE)
    q = model.quadrature
    model.grid_in = q.quad_grid_to_device(
        q.get_quad_grid(q.midpoint_vecs, [30], [0], [1]), DEVICE)
    model.grid_out = q.quad_grid_to_device(
        q.get_quad_grid(q.midpoint_vecs, [15], [0], [0.5]), DEVICE)
    return model


def predict(name, model, x, training=False):
    if name == "SHIFT":
        k = 2 if training else 8
        mu, var = shift.predict(model, x, ti, to, k)
        pred = mu.mean(dim=0)
    else:
        pred = model(x, [model.grid_out, model.grid_in])
    assert pred.shape == (x.shape[0], 15, 2)
    assert torch.isfinite(pred).all()
    return pred


@torch.no_grad()
def evaluate(name, model, dataset, rollout=False):
    model.eval()
    sq = raw_sq = 0.0
    n = 0
    for x, y in DataLoader(dataset, batch_size=1):
        x, y = x.to(DEVICE), y.to(DEVICE)
        p = predict(name, model, x)
        if rollout:
            p2 = predict(name, model, torch.cat([x[:, 15:], p], dim=1))
            p = torch.cat([p, p2], dim=1)
        assert p.shape == y.shape
        error = p - y
        sq += error.square().sum().item()
        raw_sq += (error * std_gpu).square().sum().item()
        n += y.numel()
    return {"mse_normalized": sq / n, "rmse_original": math.sqrt(raw_sq / n)}


def run(name, seed):
    out = OUT / name / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    if result_path.exists():
        print("SKIP:", name, seed)
        return
    model = make_model(name, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, bad, start = float("inf"), 0, 1
    last_path, best_path = out / "last.pt", out / "best.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, bad, start = state["best"], state["bad"], state["epoch"] + 1
        torch.set_rng_state(state["rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        print("RESUME:", name, seed, "EPOCH", start)

    for epoch in range(start, EPOCHS + 1):
        if bad >= PATIENCE:
            break
        model.train()
        loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                            generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for step, (x, y) in enumerate(loader, 1):
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = predict(name, model, x, training=True)
            loss = (pred - y).square().mean()
            assert loss.requires_grad and torch.isfinite(loss)
            group_start = ((step - 1) // ACCUM) * ACCUM
            group_size = min(ACCUM, len(loader) - group_start)
            (loss / group_size).backward()
            if step % ACCUM == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            total += loss.item()
            if step % 500 == 0:
                print("TRAIN", name, "seed=", seed, "epoch=", epoch,
                      "step=", step, "/", len(loader), "loss=", total / step)
        val = evaluate(name, model, val_ds)
        score = val["mse_normalized"]
        scheduler.step(score)
        if score < best:
            best, bad = score, 0
            save_pt(best_path, model.state_dict())
        else:
            bad += 1
        save_pt(last_path, {
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch,
            "best": best, "bad": bad, "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state()})
        print("EPOCH", epoch, name, seed, "VAL MSE:", score, "BEST:", best)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    result = evaluate(name, model, test_ds, rollout=True)
    result.update({"model": name, "seed": seed, "best_validation_mse": best})
    save_json(result_path, result)
    print("COMPLETE:", result)
    del model
    torch.cuda.empty_cache()


def summary():
    for name in ("KRNO", "SHIFT"):
        values = []
        for seed in SEEDS:
            path = OUT / name / f"seed{seed}" / "result.json"
            if path.exists():
                value = json.loads(path.read_text())["rmse_original"]
                values.append(value)
                print(name, seed, "RMSE:", value)
        print(name, "COMPLETED:", len(values), "/4")
        if len(values) >= 2:
            print("RMSE: %.8f +/- %.8f" %
                  (statistics.mean(values), statistics.stdev(values)))


def smoke():
    x, y = train_ds[0]
    x, y = x.unsqueeze(0).to(DEVICE), y.unsqueeze(0).to(DEVICE)
    for name in ("KRNO", "SHIFT"):
        model = make_model(name, 2021)
        model.train()
        p = predict(name, model, x, training=True)
        loss = (p - y).square().mean()
        assert loss.requires_grad
        loss.backward()
        # Use the evaluation sample count for the second block.
        model.eval()
        with torch.no_grad():
            p2 = predict(name, model, torch.cat([x[:, 15:], p.detach()], dim=1))
        assert p2.shape == (1, 15, 2)
        print("SMOKE PASS:", name)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "run"
    if action == "smoke":
        smoke()
    elif action == "summary":
        summary()
    elif action == "run":
        for seed in SEEDS:
            for name in ("KRNO", "SHIFT"):
                run(name, seed)
                summary()
        print("ALL RUNS COMPLETED")
    else:
        raise ValueError("Expected run, smoke, or summary")
