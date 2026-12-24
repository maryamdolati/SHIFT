import os
import sys
import csv
import json
import math
import time
import random
import hashlib
import statistics
import importlib.util

from pathlib import Path

import numpy as np
import torch


# ========================================================
# Configuration
# ========================================================

OLD = Path(os.environ["OLD"])
OUT = Path(os.environ["SWEEP"])

DEADLINE = int(os.environ.get("SWEEP_DEADLINE", "0"))

DEVICE = torch.device("cuda:0")

K_VALUES = (1, 2, 4, 8, 16, 32, 64, 128) if sys.argv[1] == 'summary' else (2, 4, 8, 16, 32, 64, 128)

K_REF = 128
REPEATS = 2
VAL_CAP = 64

K_TRAIN = 2

LOG2PI = math.log(2*math.pi)

SPECS = {
    "mimic": (
        "mimic_protocol",
        "mimic_fast.py",
        (1, 2, 3, 4, 5)
    ),
    "ushcn": (
        "ushcn_protocol",
        "ushcn_fast.py",
        (1, 2, 3, 4, 5)
    ),
    "trajectory": (
        "trajectory_protocol",
        "trajectory_fast.py",
        (2021, 2023, 2025, 2027)
    )
}


def check_time():

    if DEADLINE and time.time() >= DEADLINE-180:

        raise SystemExit(
            "GPU deadline approaching. Completed results preserved."
        )


def save_json(path, value):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )
    )

    tmp.replace(path)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024*1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_batch(batch):

    return {
        k: v.detach().cpu().clone()
        if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def gpu_batch(batch):

    return {
        k: v.to(DEVICE)
        if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


# ========================================================
# Import verified dataset-specific launchers
# ========================================================

def import_launcher(dataset):

    folder, filename, seeds = SPECS[dataset]

    base = OLD/folder

    os.environ["BASE"] = str(base)

    path = base/filename

    assert path.is_file(), path

    spec = importlib.util.spec_from_file_location(
        "verified_launcher",
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    module.install_mc()

    return module, base, seeds


# ========================================================
# Fixed validation windows
# ========================================================

def validation_batches(dataset, mod, seed):

    set_seed(seed)

    batches = []
    ids = []

    if dataset == "trajectory":

        _, val, _ = mod.load_data(seed)

        ds = val.dataset

        idx = np.sort(
            np.random.default_rng(2026).choice(
                len(ds),
                min(VAL_CAP, len(ds)),
                replace=False
            )
        ).tolist()

        for i in idx:

            b = torch.utils.data.default_collate(
                [ds[i]]
            )

            batches.append(cpu_batch(b))
            ids.append(i)

        original = len(ds)

    else:

        args = mod.make_args(seed)

        data, manifest = mod.load_data(
            args, seed
        )

        gen = data["val_dataloader"]

        original = data["n_val_batches"]

        next_batch = getattr(
            mod, "next_batch", None
        )

        if next_batch is None:

            next_batch = mod.batch_next

        candidates = []

        for i in range(original):

            b = next_batch(gen)

            if b is not None:

                candidates.append(
                    (i, cpu_batch(b))
                )

        assert candidates

        chosen = np.sort(
            np.random.default_rng(2026).choice(
                len(candidates),
                min(VAL_CAP, len(candidates)),
                replace=False
            )
        ).tolist()

        for j in chosen:

            i, b = candidates[j]

            batches.append(b)
            ids.append(i)

    assert batches

    h = hashlib.sha256()

    for batch in batches:

        for k, v in sorted(batch.items()):

            if torch.is_tensor(v):

                h.update(k.encode())

                h.update(
                    str(tuple(v.shape)).encode()
                )

                h.update(
                    v.contiguous().numpy().tobytes()
                )

    manifest = dict(
        dataset=dataset,
        split="validation",
        original_validation_batches=original,
        selected_valid_batches=len(batches),
        selected_indices=ids,
        selection_seed=2026,
        tensor_sha256=h.hexdigest()
    )

    path = OUT/f"{dataset}_validation_manifest.json"

    if path.exists():

        assert json.loads(
            path.read_text()
        ) == manifest

    else:

        save_json(path, manifest)

    print(
        "FIXED VALIDATION:",
        dataset,
        len(batches),
        "/",
        original
    )

    return batches, manifest


# ========================================================
# Load existing models without training
# ========================================================

def load_model(dataset, mod, base, seed, objective):

    folder = (
        base/"fast_runs"/objective
        /f"K{K_TRAIN}_seed{seed}"
    )

    checkpoint = folder/"best.pt"
    result = folder/"result.json"

    assert checkpoint.is_file(), checkpoint
    assert result.is_file(), result

    metadata = json.loads(
        result.read_text()
    )

    model, params = mod.new_model(
        seed, K_TRAIN
    )

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    if dataset == "ushcn":

        args = mod.make_args(seed)

        args.ndim = mod.INPUT_DIM

        mod.apply_runtime(
            model,
            args,
            int(metadata["best_epoch"])
        )

    model.eval()

    for p in model.parameters():

        p.requires_grad_(False)

    print(
        "STRICT CHECKPOINT LOAD: PASS",
        dataset,
        seed,
        objective,
        params
    )

    return model, checkpoint, result, params


# ========================================================
# Forecast and synchronized GPU timing
# ========================================================

@torch.no_grad()
def forecast(model, batch, K, rng_seed):

    set_seed(rng_seed)

    model.mc_samples_eval = K

    os.environ["PTG_MC_EVAL"] = str(K)

    b = gpu_batch(batch)

    torch.cuda.synchronize()

    start = time.perf_counter()

    model.forecasting(
        b["tp_to_predict"],
        b["observed_data"],
        b["observed_tp"],
        b["observed_mask"]
    )

    torch.cuda.synchronize()

    latency_ms = (
        time.perf_counter()-start
    )*1000

    mu = model._live_mu
    lv = model._live_lv

    y = b["data_to_predict"]
    mask = b["mask_predicted_data"].bool()

    assert mu.shape == lv.shape

    assert mu.shape[0] == K, (
        "Actual number of samples differs:",
        mu.shape, K
    )

    assert mu.shape[1:] == y.shape == mask.shape

    assert y.shape[0] == 1

    assert mask.any()

    mu = mu[:, mask].double()

    var = (
        lv[:, mask].exp()
        .clamp(min=1e-6, max=1.0)
        .double()
    )

    y = y[mask].double()

    assert torch.isfinite(mu).all()
    assert torch.isfinite(var).all()
    assert torch.isfinite(y).all()

    return mu, var, y, latency_ms


# ========================================================
# Exact scalar-marginal Gaussian mixture metrics
# ========================================================

def gaussian_abs(delta, sd):

    z = delta/sd

    return (
        sd*math.sqrt(2/math.pi)
        *torch.exp(-0.5*z.square())
        +delta*torch.erf(z/math.sqrt(2))
    )


@torch.no_grad()
def measure(mu, var, y):

    K = mu.shape[0]

    pred = mu.mean(dim=0)

    ut = mu.var(
        dim=0,
        unbiased=False
    )

    uv = var.mean(dim=0)

    lp = -0.5*(
        LOG2PI
        +var.log()
        +(mu-y).square()/var
    )

    nll = (
        -torch.logsumexp(lp, dim=0)
        +math.log(K)
    )

    pit = (
        0.5*(
            1+torch.erf(
                (y-mu)/(2*var).sqrt()
            )
        )
    ).mean(dim=0)

    crps = 0.0

    for j in range(0, y.numel(), 64):

        m = mu[:, j:j+64]
        v = var[:, j:j+64]
        z = y[j:j+64]

        a1 = gaussian_abs(
            m-z, v.sqrt()
        ).mean(dim=0)

        a2 = gaussian_abs(
            m[:, None]-m[None, :],
            (
                v[:, None]+v[None, :]
            ).sqrt()
        ).mean(dim=(0, 1))

        crps += float(
            (a1-0.5*a2).sum()
        )

    sums = dict(
        mse=float((pred-y).square().sum()),
        mae=float((pred-y).abs().sum()),
        marginal_nll=float(nll.sum()),
        crps=crps,
        u_temporal=float(ut.sum()),
        u_value=float(uv.sum()),
        pit_mean=float(pit.sum())
    )

    for level in (50, 80, 95):

        a = (1-level/100)/2

        sums["coverage"+str(level)] = float(
            ((pit >= a)&(pit <= 1-a)).sum()
        )

    return sums, pred, ut, uv


# ========================================================
# Independent high-K reference
# ========================================================

@torch.no_grad()
def evaluate(
    model,
    batches,
    K,
    repeat,
    seed,
    reference=None
):

    # Warmup excluded from measured latency.
    for j in range(3):

        forecast(
            model,
            batches[j % len(batches)],
            K,
            900000+j
        )

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    sums = {}
    latencies = []

    n = 0

    ref_cache = []

    ut_abs_error = 0.0
    uv_abs_error = 0.0
    pred_sq_error = 0.0

    ref_ut_sum = 0.0

    for i, b in enumerate(batches):

        check_time()

        # Reference and evaluation draws use different seeds.
        draw_seed = (
            100000000
            +seed*10000
            +K*1000
            +(repeat+2)*100
            +i
        )

        mu, var, y, ms = forecast(
            model,
            b,
            K,
            draw_seed
        )

        peak = (
            torch.cuda.max_memory_allocated()
            /1024**2
        )

        values, pred, ut, uv = measure(
            mu, var, y
        )

        for k, v in values.items():

            sums[k] = sums.get(k, 0.0)+v

        n += y.numel()

        latencies.append(ms)

        if reference is None:

            ref_cache.append(
                (
                    pred.cpu(),
                    ut.cpu(),
                    uv.cpu()
                )
            )

        else:

            rp, rt, rv = [
                x.to(DEVICE)
                for x in reference[i]
            ]

            assert pred.shape == rp.shape

            pred_sq_error += float(
                (pred-rp).square().sum()
            )

            ut_abs_error += float(
                (ut-rt).abs().sum()
            )

            uv_abs_error += float(
                (uv-rv).abs().sum()
            )

            ref_ut_sum += float(rt.sum())

    assert n > 0

    out = {
        k: v/n
        for k, v in sums.items()
    }

    out.update(
        rmse=math.sqrt(out["mse"]),
        u_total=out["u_temporal"]+out["u_value"],
        scalar_observations=n,
        validation_windows=len(batches),
        latency_mean_ms=statistics.mean(latencies),
        latency_median_ms=statistics.median(latencies),
        latency_p95_ms=float(
            np.percentile(latencies, 95)
        ),
        peak_gpu_memory_mib=peak
    )

    out["calibration_error"] = sum(
        abs(out["coverage"+str(c)]-c/100)
        for c in (50, 80, 95)
    )/3

    out["temporal_share_percent"] = (
        100*out["u_temporal"]
        /max(out["u_total"], 1e-30)
    )

    if reference is not None:

        out.update(
            prediction_rmse_vs_ref=math.sqrt(
                pred_sq_error/n
            ),
            temporal_mae_vs_ref=ut_abs_error/n,
            value_mae_vs_ref=uv_abs_error/n,
            temporal_relative_l1_error=(
                ut_abs_error
                /max(ref_ut_sum, 1e-30)
            )
        )

    if K == 1:

        assert out["u_temporal"] == 0.0

    assert all(
        math.isfinite(v)
        for v in out.values()
    )

    return out, ref_cache


# ========================================================
# Evaluate existing checkpoints
# ========================================================

def run_dataset(dataset):

    assert torch.cuda.is_available()

    mod, base, seeds = import_launcher(dataset)

    batches, manifest = validation_batches(
        dataset,
        mod,
        seeds[0]
    )

    for seed in seeds:

        for objective in (
            "conditional",
            "mixture"
        ):

            check_time()

            dst = (
                OUT/"runs"/dataset/objective
                /f"seed{seed}"
            )

            dst.mkdir(
                parents=True,
                exist_ok=True
            )

            final = dst/"result.json"

            if final.exists():

                old = json.loads(
                    final.read_text()
                )

                assert len(old["rows"]) == (
                    len(K_VALUES)*REPEATS
                )

                assert old["validation_manifest"] == manifest

                assert old["script_sha256"] == sha(__file__)

                print(
                    "SKIP COMPLETED:",
                    dataset, seed, objective
                )

                continue

            model, ckpt, result, params = load_model(
                dataset,
                mod,
                base,
                seed,
                objective
            )

            print(
                "REFERENCE K=128:",
                dataset,
                seed,
                objective
            )

            ref_metrics, reference = evaluate(
                model,
                batches,
                K_REF,
                -1,
                seed,
                reference=None
            )

            rows = []

            for K in K_VALUES:

                for rep in range(REPEATS):

                    metrics, _ = evaluate(
                        model,
                        batches,
                        K,
                        rep,
                        seed,
                        reference=reference
                    )

                    row = dict(
                        dataset=dataset,
                        seed=seed,
                        objective=objective,
                        K_train=K_TRAIN,
                        K_eval=K,
                        repeat=rep,
                        parameters=params
                    )

                    row.update(metrics)

                    row["latency_ratio_vs_K128"] = (
                        metrics["latency_median_ms"]
                        /ref_metrics["latency_median_ms"]
                    )

                    row["temporal_mean_ratio_vs_ref"] = (
                        metrics["u_temporal"]
                        /max(
                            ref_metrics["u_temporal"],
                            1e-30
                        )
                    )

                    rows.append(row)

                    save_json(
                        dst/"partial.json",
                        rows
                    )

                    print(
                        "MC EVAL COMPLETE",
                        dataset,
                        seed,
                        objective,
                        "K=", K,
                        "repeat=", rep,
                        "Utemp=", metrics["u_temporal"],
                        "CRPS=", metrics["crps"],
                        "RefRelativeL1=",
                        metrics["temporal_relative_l1_error"],
                        "LatencyMS=",
                        metrics["latency_median_ms"],
                        flush=True
                    )

            save_json(
                final,
                dict(
                    dataset=dataset,
                    objective=objective,
                    seed=seed,
                    K_train=K_TRAIN,
                    K_reference=K_REF,
                    reference=ref_metrics,
                    checkpoint_sha256=sha(ckpt),
                    original_result_sha256=sha(result),
                    script_sha256=sha(__file__),
                    launcher_sha256=sha(mod.__file__),
                    gpu=torch.cuda.get_device_name(0),
                    validation_manifest=manifest,
                    rows=rows
                )
            )

            del model
            del reference

            torch.cuda.empty_cache()

            print(
                "CHECKPOINT COMPLETE:",
                dataset, seed, objective
            )


# ========================================================
# Statistical summary across training seeds
# ========================================================

def summarize():

    rows = []
    references = []

    for path in sorted(
        OUT.glob("runs/*/*/*/result.json")
    ):

        data = json.loads(
            path.read_text()
        )

        assert len(data["rows"]) == ((8 if data["dataset"] == "mimic" else 7)*REPEATS)

        rows.extend(data["rows"])

        references.append(dict(
            dataset=data["dataset"],
            seed=data["seed"],
            objective=data["objective"],
            K_eval=K_REF,
            **data["reference"]
        ))

    if not rows:

        print("NO COMPLETED SWEEPS")

        return

    fields = [
        "rmse",
        "marginal_nll",
        "crps",
        "calibration_error",
        "coverage95",
        "u_temporal",
        "u_value",
        "u_total",
        "temporal_share_percent",
        "prediction_rmse_vs_ref",
        "temporal_mae_vs_ref",
        "temporal_relative_l1_error",
        "temporal_mean_ratio_vs_ref",
        "latency_median_ms",
        "latency_p95_ms",
        "latency_ratio_vs_K128",
        "peak_gpu_memory_mib"
    ]

    summary = []

    for dataset in SPECS:

        for objective in (
            "conditional",
            "mixture"
        ):

            for K in K_VALUES:

                rr = [
                    r for r in rows
                    if r["dataset"] == dataset
                    and r["objective"] == objective
                    and r["K_eval"] == K
                ]

                if not rr:
                    continue

                seeds = sorted({
                    r["seed"] for r in rr
                })

                row = dict(
                    dataset=dataset,
                    objective=objective,
                    K_train=K_TRAIN,
                    K_eval=K,
                    n_seeds=len(seeds),
                    mc_repeats=REPEATS
                )

                for field in fields:

                    # Average MC repetitions within seed first.
                    # Do not treat repeats as independent models.

                    values = [
                        statistics.mean([
                            r[field] for r in rr
                            if r["seed"] == seed
                        ])
                        for seed in seeds
                    ]

                    row[field+"_mean"] = (
                        statistics.mean(values)
                    )

                    row[field+"_std"] = (
                        statistics.stdev(values)
                        if len(values)>1 else 0.0
                    )

                summary.append(row)

    def write_csv(path, values):

        with path.open("w") as f:

            w = csv.DictWriter(
                f,
                fieldnames=list(values[0])
            )

            w.writeheader()
            w.writerows(values)

    write_csv(
        OUT/"all_mc_runs.csv",
        rows
    )

    write_csv(
        OUT/"reference_K128.csv",
        references
    )

    write_csv(
        OUT/"paper_summary.csv",
        summary
    )

    save_json(
        OUT/"paper_summary.json",
        summary
    )

    print(
        "COMPLETED CHECKPOINTS:",
        len(references), "/28"
    )

    print(
        "COMPLETED MC EVALUATIONS:",
        len(rows), "/412"
    )

    print(
        "SUMMARY SAVED:",
        OUT/"paper_summary.csv"
    )


if __name__ == "__main__":

    if sys.argv[1] == "summary":

        summarize()

    else:

        run_dataset(sys.argv[1])
