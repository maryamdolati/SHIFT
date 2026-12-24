#!/usr/bin/env python3
"""Run two reviewer controls using the existing Context-head experiment.

No data regeneration, source-tree edits, or overwrite of original results.
Requires original train_ambiguity.py/stable_warp_launcher.py and CUDA env.
Finite mixture head: uniform 8 components (same count as K_TRAIN), exact
integration for every split. Component index is shared over the horizon.
Hidden-context experiment: remove the explicit ambiguity/noise channel.
The latter is a negative control, not evidence of blind source recovery.
"""
import argparse
import ast
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

SEEDS = (11, 22, 33, 44, 55)
VARIANTS = {
    "mixture": ("fixed_mixture", "deterministic_mixture"),
    "hidden": ("deterministic", "random", "full"),
}
DIRS = {
    "mixture": "CONTROLLED_AMBIGUITY_MIXTURE_HEAD_v1",
    "hidden": "CONTROLLED_AMBIGUITY_NO_EXPLICIT_CONTEXT_v1",
}
BASELINE = "controlled_temporal_ambiguity_context_head"
METRICS = ("mse", "joint_nll", "marginal_nll", "crps",
           "calibration_error", "offdiag_covariance_mae")

# Inserted just before the existing trainer's command dispatcher. All
# train/evaluate/score functions remain unchanged.
INJECTION = r'''
# === Reviewer control: added in the isolated copy only ===
_CONTROL_KIND = __KIND__
_CONTROL_EXPECTED_ROOT = Path(__DEST__)
assert ROOT.resolve() == _CONTROL_EXPECTED_ROOT.resolve(), (
    "Refusing to run outside the isolated reviewer destination", ROOT)
assert tuple(SEEDS) == (11, 22, 33, 44, 55)
assert (K_TRAIN, K_VAL, K_TEST) == (8, 16, 64)
assert (MAX_EPOCHS, MIN_EPOCHS, PATIENCE, BATCH, EVAL_BATCH) == (50, 10, 8, 32, 16)
assert LR == 3e-4 and WEIGHT_DECAY == 1e-6

_control_make = make_model
_control_forward = forward
_control_smoke = smoke
_control_original_variants = dict(VARIANTS)

# Match code and fixed split to the original audited experiment.
for _k, _expected in __EXPECTED__.items():
    assert source_hashes.get(_k) == _expected, (
        "Original source changed since baseline training", _k,
        source_hashes.get(_k), _expected)
source_hashes["review_control_parent_script"] = __PARENT_HASH__
source_hashes["review_control_parent_launcher"] = __LAUNCHER_HASH__

def _control_history(batch):
    # No fuzzy scan of targets. Only named history fields are permitted.
    for key in ("x", "observed_data", "history", "inputs", "context", "values"):
        x = batch.get(key)
        if torch.is_tensor(x) and x.ndim == 3:
            if tuple(x.shape[1:]) == (64, 2):
                return key, x, False
            if tuple(x.shape[1:]) == (2, 64):
                return key, x.transpose(1, 2), True
    raise RuntimeError("Expected observed (B,64,2) history; batch keys: "
                       + str(list(batch.keys())))

def _control_check_context(x):
    # As specified in the manuscript, channel 1 is the normalized
    # ambiguity level in the first half, noise level in the second half.
    level = x[..., 1]
    assert torch.allclose(level[:, :32], level[:, :1].expand(-1, 32)), (
        "Second channel is not constant in the first half")
    assert torch.allclose(level[:, 32:], level[:, 32:33].expand(-1, 32)), (
        "Second channel is not constant in the second half")

if _CONTROL_KIND == "mixture":
    VARIANTS = {
        "fixed_mixture": _control_original_variants["fixed"],
        "deterministic_mixture": _control_original_variants["deterministic"],
    }

    class ReviewerMixture(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.components = 8
            # base mean, log variance, 4 observed context statistics,
            # normalized forecast lead time. One head shared over leads.
            self.head = torch.nn.Sequential(
                torch.nn.Linear(7, 32), torch.nn.GELU(),
                torch.nn.Linear(32, 2*self.components))
            torch.nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)
            torch.nn.init.zeros_(self.head[-1].bias)

    def make_model(variant, seed):
        # Native fixed/deterministic warp preserved; original context
        # variance head remains inside the base model.
        backbone = _control_make(variant, seed)
        model = ReviewerMixture(backbone).to(DEVICE)
        return model

    def forward(model, batch, k):
        mu, var, y = _control_forward(model.backbone, batch, k)
        assert torch.allclose(mu, mu[:, :1].expand_as(mu), atol=1e-6, rtol=1e-5), (
            "Base means are stochastic; this is not a deterministic-warp control")
        assert torch.allclose(var, var[:, :1].expand_as(var), atol=1e-6, rtol=1e-5), (
            "Base variances differ across geometry samples")
        mu0, var0 = mu[:, 0], var[:, 0]
        assert mu0.ndim == 3 and mu0.shape[-1] == 1
        _, x, _ = _control_history(batch)
        x = x.to(mu0)
        context = torch.cat((x[:, :32].mean(dim=1),
                             x[:, 32:].mean(dim=1)), dim=-1)
        b, h, _ = mu0.shape
        ctx = context[:, None, :].expand(b, h, 4)
        lead = torch.linspace(0., 1., h, device=mu0.device, dtype=mu0.dtype)
        lead = lead[None, :, None].expand(b, h, 1)
        features = torch.cat((mu0, var0.log(), ctx, lead), dim=-1)
        out = model.head(features)
        shift, log_scale = out.chunk(2, dim=-1)
        # Uniform weights; zero-mean offsets preserve the deterministic
        # point forecast as the mixture mean while allowing covariance.
        shift = shift - shift.mean(dim=-1, keepdim=True)
        means = (mu0 + shift).transpose(1, 2).unsqueeze(-1)
        variances = (var0.log() + log_scale.clamp(-6., 6.)).clamp(
            -16., 12.).exp().transpose(1, 2).unsqueeze(-1)
        assert means.shape == variances.shape == (b, model.components, h, 1)
        assert torch.isfinite(means).all() and torch.isfinite(variances).all()
        assert torch.allclose(means.mean(dim=1), mu0, atol=2e-6, rtol=2e-5)
        return means, variances, y

elif _CONTROL_KIND == "hidden":
    VARIANTS = {v: _control_original_variants[v]
                for v in ("deterministic", "random", "full")}

    def forward(model, batch, k):
        key, x, transposed = _control_history(batch)
        masked = x.clone()
        # Do not remove the signal channel or change data split or target.
        masked[..., 1] = 0
        b = dict(batch)
        b[key] = masked.transpose(1, 2).contiguous() if transposed else masked
        return _control_forward(model, b, k)

else:
    raise ValueError(_CONTROL_KIND)

def smoke():
    batch = next(iter(make_loader("train", 4, 11)))
    _, history, _ = _control_history(batch)
    _control_check_context(history)
    for variant in VARIANTS:
        model = make_model(variant, 11)
        model.train()
        mu, var, y = forward(model, batch, K_TRAIN)
        loss = joint_nll(mu, var, y).mean()
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        if _CONTROL_KIND == "mixture":
            assert mu.shape[1] == 8
            assert model.head[-1].weight.grad is not None
            assert model.head[-1].weight.grad.abs().sum() > 0
            assert mu.var(dim=1, unbiased=False).max() > 0
            print("REVIEWER_HEAD_PARAMETERS:",
                  sum(p.numel() for p in model.head.parameters()))
        elif variant in ("random", "full"):
            assert mu.shape[1] == K_TRAIN
        print("REVIEWER_SMOKE_PASS", _CONTROL_KIND, variant,
              tuple(mu.shape), float(loss.detach()), r.trainable_parameters(model),
              flush=True)
        del model, mu, var, loss, grads
        gc.collect()
        torch.cuda.empty_cache()
# === End reviewer control ===

'''


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_result(root, variant, seed):
    p = root / "runs" / variant / f"seed{seed}" / "result.json"
    if not p.is_file():
        return None
    obj = json.loads(p.read_text())
    cfg = obj["config"]
    if cfg["seed"] != seed or cfg["variant"] != variant:
        raise ValueError(f"unexpected variant or seed: {p}")
    rows = [r for r in obj["groups"] if int(r["group"]) == -1]
    if len(rows) != 1:
        raise ValueError(f"missing unique overall test row: {p}")
    if any(not math.isfinite(float(rows[0][k])) for k in METRICS):
        raise ValueError(f"nonfinite metric: {p}")
    return obj, rows[0]


def original_records(src):
    records = []
    for variant in ("fixed", "deterministic", "random", "full"):
        for seed in SEEDS:
            result = read_result(src, variant, seed)
            if result is None:
                raise FileNotFoundError(f"Missing original context result: {variant} seed{seed}")
            records.append(result)
    return records


def verify_baseline(src):
    records = original_records(src)
    configs = [obj["config"] for obj, _ in records]
    first = configs[0]
    keys = ("max_epochs", "min_epochs", "patience", "batch_size",
            "eval_batch_size", "k_train", "k_val", "k_test", "lr",
            "weight_decay", "objective", "variance_head", "data_sha256",
            "source_hashes")
    for conf in configs:
        for key in keys:
            if conf.get(key) != first.get(key):
                raise RuntimeError(f"Original baseline configs disagree: {key}")
    settings = dict(max_epochs=50, min_epochs=10, patience=8,
                    batch_size=32, eval_batch_size=16, k_train=8,
                    k_val=16, k_test=64, lr=3e-4, weight_decay=1e-6,
                    objective="joint_mixture_nll")
    for key, expected in settings.items():
        if first.get(key) != expected:
            raise RuntimeError(f"Original config differs from expected {key}: {first.get(key)!r}")
    if first.get("variance_head") != "context":
        raise RuntimeError(f"Expected context variance head, got {first.get('variance_head')!r}")
    if first["data_sha256"] != sha(src/"data"/"protocol.json"):
        raise RuntimeError("Data protocol hash mismatch")
    trainer = src/"train_ambiguity.py"
    launcher = src/"stable_warp_launcher.py"
    if first["source_hashes"].get("training_script") != sha(trainer):
        raise RuntimeError("The original trainer differs from the one stored in baseline results")
    protocol = json.loads((src/"stable_warp_protocol.json").read_text())
    for key, p in (("training_script_sha256", trainer), ("launcher_sha256", launcher)):
        if protocol.get(key) != sha(p):
            raise RuntimeError(f"Original stable-warp protocol hash mismatch: {key}")
    return first


def write_same_or_new(path, content):
    if path.exists():
        if path.read_bytes() != content.encode("utf-8"):
            raise RuntimeError(f"Refusing to change existing file: {path}; use new experiment version")
    else:
        path.write_text(content)


def prepare(src, dest, kind):
    config = verify_baseline(src)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"logs").mkdir(exist_ok=True)
    data = dest/"data"
    if not data.exists():
        data.symlink_to((src/"data").resolve(), target_is_directory=True)
    if not data.is_symlink() or data.resolve() != (src/"data").resolve():
        raise RuntimeError("Existing data path does not link to original data")

    trainer = src/"train_ambiguity.py"
    launcher = src/"stable_warp_launcher.py"
    old = trainer.read_text()
    tree = ast.parse(old)
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    required = {"make_model", "forward", "smoke", "train", "evaluate",
                "summarize", "joint_nll", "score_batch", "make_loader"}
    if not required <= names:
        raise RuntimeError("Unexpected trainer structure: " + repr(required - names))
    dispatch = [n for n in tree.body if isinstance(n, ast.If)
                and isinstance(n.test, ast.Compare)
                and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"]
    if len(dispatch) != 1:
        raise RuntimeError("Cannot locate original command dispatcher")
    insert = INJECTION
    expected = {k: v for k, v in config["source_hashes"].items()
                if k in ("runner", "controls", "configuration")}
    for token, value in {
        "__KIND__":kind, "__DEST__":str(dest.resolve()),
        "__EXPECTED__":expected, "__PARENT_HASH__":sha(trainer),
        "__LAUNCHER_HASH__":sha(launcher),
    }.items():
        insert = insert.replace(token, repr(value))
    lines = old.splitlines(keepends=True)
    idx = dispatch[0].lineno-1
    patched = "".join(lines[:idx]) + "\n" + insert + "".join(lines[idx:])
    # Refuse accidental execution against the original output directory
    # before the existing trainer starts creating results.
    patched = patched.replace('ROOT = Path(os.environ["AMB"])',
                               'ROOT = Path(os.environ["AMB"])\n'
                               f'assert ROOT.resolve() == Path({str(dest.resolve())!r})')
    patched = patched.replace('"/20"', repr("/"+str(len(VARIANTS[kind])*len(SEEDS))))
    compile(patched, str(dest/"train_ambiguity.py"), "exec")

    launch_code = launcher.read_text()
    if "train_ambiguity.py" not in launch_code or "stable_forward" not in launch_code:
        raise RuntimeError("Unrecognized stable warp launcher; inspect before running")
    # Most launchers get the root from AMB or __file__. For old hard-coded
    # launchers, redirect the exact source path/name in the copied script.
    launch_code = launch_code.replace(str(src), str(dest)).replace(BASELINE, dest.name)
    compile(launch_code, str(dest/"stable_warp_launcher.py"), "exec")
    write_same_or_new(dest/"train_ambiguity.py", patched)
    write_same_or_new(dest/"stable_warp_launcher.py", launch_code)
    write_same_or_new(dest/"reviewer_protocol.json", json.dumps({
        "control": kind, "source": str(src), "parent_train_sha256": sha(trainer),
        "parent_launcher_sha256": sha(launcher),
        "original_config": config,
        "mixture_components": 8 if kind == "mixture" else None,
        "mixture_weights": "uniform" if kind == "mixture" else None,
        "mixture_integration": "exact on train, validation and test" if kind == "mixture" else None,
        "mask": "channel 1 zero in every split" if kind == "hidden" else None,
        "interpretation": ("Between-component variance is not temporal warp uncertainty."
                           if kind == "mixture" else
                           "Negative control: true per-example levels are hidden, so blind source recovery is not identifiable.")
    }, indent=2)+"\n")
    print("PREPARED:", dest, flush=True)


def table(work, kind):
    src = work/BASELINE
    dest = work/DIRS[kind]
    rows = []
    pairs = []
    if kind == "mixture":
        pairs = [(src, "fixed", "Fixed-coordinate + Gaussian"),
                 (src, "deterministic", "Deterministic warp + Gaussian"),
                 (dest, "fixed_mixture", "Fixed-coordinate + Mixture"),
                 (dest, "deterministic_mixture", "Deterministic warp + Mixture"),
                 (src, "random", "Random stochastic warp"),
                 (src, "full", "Full SHIFT")]
        metrics = METRICS
    else:
        for v in VARIANTS[kind]:
            pairs += [(src, v, v+" / explicit context"),
                      (dest, v, v+" / hidden levels")]
        # Existing per-example conditional oracle is inappropriate as a
        # recovery target when levels are deliberately hidden.
        metrics = METRICS[:-1]
    by_seed = []
    print(" | ".join(("Variant", "n", *metrics)))
    complete = True
    for base, variant, label in pairs:
        found = []
        for seed in SEEDS:
            record = read_result(base, variant, seed)
            if record is not None:
                obj, vals = record
                found.append(vals)
                by_seed.append(dict(variant=label, seed=seed,
                                    parameters=obj.get("parameters"),
                                    **{k: vals[k] for k in metrics}))
        n = len(found)
        complete &= n == len(SEEDS)
        row = dict(variant=label, n_seeds=n)
        for k in metrics:
            vals = [float(v[k]) for v in found]
            row[k+"_mean"] = statistics.mean(vals) if n else ""
            row[k+"_sd"] = statistics.stdev(vals) if n >= 2 else ""
        rows.append(row)
        def fmt(k):
            if n == 0:
                return "--"
            return f"{row[k+'_mean']:.5f}" + (
                f" +/- {row[k+'_sd']:.5f}" if n >= 2 else "")
        print(" | ".join((label, f"{n}/5", *(fmt(k) for k in metrics))))
    dest.mkdir(parents=True, exist_ok=True)
    prefix = ("table5" if kind == "mixture" else "hidden_context")
    for name, data in ((prefix+"_summary.csv", rows), (prefix+"_per_seed.csv", by_seed)):
        if data:
            p = dest/name
            with p.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    print("ALL COMPLETE" if complete else "PARTIAL — missing seeds must not be published as full results")
    print("CSV:", dest)
    return complete


def audit(work):
    for folder in ("controlled_temporal_ambiguity", BASELINE):
        src = work/folder
        print("\nAUDIT:", src)
        for v in ("fixed", "deterministic", "random", "full"):
            results = [read_result(src, v, s) for s in SEEDS]
            results = [r[1] for r in results if r is not None]
            print(v, len(results), {k: round(statistics.mean(float(r[k]) for r in results), 5)
                                     for k in METRICS} if results else "MISSING")
    print("\nCompare the bounded-head full row with the manuscript; no files changed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "smoke", "run", "summary", "audit"))
    p.add_argument("kind", nargs="?", choices=tuple(DIRS), default="mixture")
    p.add_argument("--work", type=Path, default=os.environ.get("WORK"), required=not bool(os.environ.get("WORK")))
    p.add_argument("--project", type=Path, default=os.environ.get("PROJECT"), required=not bool(os.environ.get("PROJECT")))
    p.add_argument("--python", type=Path)
    a = p.parse_args()
    work = a.work.resolve()
    project = a.project.resolve()
    if a.action == "audit":
        audit(work)
        return
    if a.action == "summary":
        table(work, a.kind)
        return
    src, dest = work/BASELINE, work/DIRS[a.kind]
    prepare(src, dest, a.kind)
    if a.action == "prepare":
        return
    native = project/"experiments/scripts/CJzj_Complete_Experiments"
    py = a.python or Path(sys.executable)
    if not native.is_dir() or not py.is_file():
        raise FileNotFoundError(f"Check paths: {native}, {py}")
    env = os.environ.copy()
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH",
                "SWEEP_DEADLINE"):
        env.pop(key, None)
    env.update(AMB=str(dest), WORK=str(work), SRC=str(project.parent),
               PYTHONPATH=os.pathsep.join(map(str, (native, project/"krno", project))),
               PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4")
    commands = ("smoke",) if a.action == "smoke" else ("train", "evaluate")
    with (dest/"launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cmd in commands:
            subprocess.run([str(py), "-u", str(dest/"stable_warp_launcher.py"), cmd],
                           cwd=native, env=env, check=True)
    if a.action == "run":
        if not table(work, a.kind):
            raise RuntimeError("Incomplete result files; inspect logs and resume")


if __name__ == "__main__":
    main()
