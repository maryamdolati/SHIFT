#!/usr/bin/env python3
"""Anonymous SHIFT objective-sensitivity experiments (single-file implementation).

Scope: the eight datasets in the 144-run K_train={2,4} experiment plan.
Requires Python 3.10+ and PyTorch. No data, original model implementation,
private infrastructure, pretrained weights, or personal identifiers are bundled.

This is a consolidated research implementation, not a byte-for-byte export of
previous dataset-specific launchers. Only the common mathematics and synthetic
training/evaluation are tested within this file. Dataset integration must be
verified against the original benchmark before claiming reproduced results.

Quick start:
    python shift_objective_ablation.py self-test
    python shift_objective_ablation.py plan
    python shift_objective_ablation.py run --dataset crypto --objective mixture \
        --k-train 4 --seed 2021 --adapter benchmark_adapter:build \
        --data-root ./data --output ./results --mode e2e
    python shift_objective_ablation.py summarize --output ./results

Adapter contract (connect the ORIGINAL dataset/model code, not synthetic data):
    build(*, dataset, protocol, seed, device, data_root) -> adapter
    adapter.model: torch.nn.Module (already initialized as in original runner)
    adapter.loader(split, epoch): iterable of native batches; test is requested
        only after loading the validation-selected checkpoint. For complete
        evaluation, no subsampling or drop_last. Return a fresh iterator.
    adapter.forecast(batch, k, split, epoch) -> Forecast
        returns graph-connected means and log variances for training and aligned
        targets/mask. Move native batches to the device inside this method.
        All shapes are [K,B,...] for components and [B,...] for targets/mask.
        Preserve original data splits, normalization, geometry, model and
        residual/output transformations. In particular, Player Trajectory test
        must use two 15-step autoregressive blocks (30 steps total) and coherent
        sample trajectories. Do not silently replace it with a 15-step test.
    adapter.loss_terms(batch, forecast, epoch, step) -> dict
        Original unweighted scalar differentiable terms other than NLL,
        named according to protocol.weights. For USHCN also return 'warmup'
        (the original schedule, in [0,1]). For Activity initialize from the
        original fine-tuning stage. For MuJoCo supply original floor/calib terms.
        PTG means the complete native, internally weighted regularizer.
    adapter.selection_parts(batch, forecast) -> (numerator, denominator)
        Exact native benchmark selection metric, aggregated across validation
        batches. For Crypto, use the original weighted RMSE components; for M4,
        the original sMAPE aggregation. No surrogate metrics are substituted.
    adapter.selection_name: string; adapter.selection_root: bool
        If True, apply sqrt to the pooled numerator/denominator (RMSE).
    adapter.metric_scale: string (describe the output space of Forecast)
Optional adapter.optimizer() and adapter.scheduler(optimizer) hooks may retain
original optimizer/scheduler implementation. Optional adapter.before_epoch(epoch)
can retain original schedules. The generic loop is a reference implementation;
if the original loop differs, use objective_losses(), compose_loss(), and
MixtureMetrics directly inside the original runner to preserve that protocol.

Calibration: mean absolute error at central 50%, 80%, and 95% coverage levels.
Temporal share is computed within each run, then averaged over seeds. NLL used
for optimization is per-example joint diagonal-Gaussian likelihood normalized
by observed scalar count; evaluation NLL is scalar marginal mixture NLL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import textwrap
import itertools
import json
import math
import random
import statistics
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional

import torch
from torch import Tensor, nn

OBJECTIVES = ('conditional', 'mixture')
K_VALUES = (2, 4)
COVERAGES = (50, 80, 95)
LOG_2PI = math.log(2 * math.pi)
VAR_FLOOR = 1e-8


@dataclass(frozen=True)
class Protocol:
    seeds: tuple[int, ...]
    k_eval: int
    original_k_train: int
    epochs: int
    accumulation: int
    lr: float
    patience: int
    weights: dict[str, float]
    parameters_paper: int
    ptg_lambdas: tuple[float, ...]  # smooth, entropy, KL, length, extra
    scheduler_factor: float = .5
    scheduler_patience: int = 2
    clip: Optional[float] = 1.0
    batch_size: int = 1
    weight_decay: float = 1e-6
    input_len: Optional[int] = None
    train_horizon: Optional[int] = None
    test_horizon: Optional[int] = None
    train_stride: Optional[int] = None
    train_cap: Optional[int] = None
    missing_rate: Optional[float] = None
    status: str = 'dataset integration pending'
    notes: str = ''


REG_SEEDS = (2021, 2024, 2025, 2027)
M4_SEEDS = (2021, 2023, 2025, 2030)
IRREG_SEEDS = (1, 2, 3, 4, 5)
M4_PTG = (.002, .00001, 0., .005, 0.)
PROTOCOLS = {
    'm4_daily': Protocol(M4_SEEDS, 16, 2, 100, 8, .0006, 15,
        {'smape_normalized': 1., 'base': .1, 'nll': .001, 'ptg': .1},
        172900, M4_PTG, input_len=45, train_horizon=14, test_horizon=14,
        train_stride=5, train_cap=3000,
        status='16 prior runs validated with dataset-specific wrapper',
        notes='Paper-aligned NLL coefficient; prior runner effective coefficient differed. Native base=MSE+0.03*masked quartic error.'),
    'm4_weekly': Protocol(M4_SEEDS, 8, 2, 100, 16, .00025, 15,
        {'base': 1., 'nll': .001, 'ptg': 1.}, 172900, M4_PTG,
        input_len=60, train_horizon=13, test_horizon=13,
        train_stride=5, train_cap=3000,
        status='16 prior runs validated with dataset-specific wrapper',
        notes='Prior local runner had 172908 parameters, not paper count 172900; NLL coefficient aligned to paper. Native base=MSE+0.03*masked quartic error.'),
    'crypto': Protocol(REG_SEEDS, 64, 4, 10, 8, .00045, 5,
        {'mse': .88, 'nll': .10, 'tail': .02, 'ptg': 1.},
        172900, (.005, .00005, .000001, .05, 0.),
        input_len=80, train_horizon=15, test_horizon=15, train_stride=500,
        status='four prior objective smoke tests passed; full integration pending',
        notes='Stride 500 is the inspected runner default, not independently verified as the paper run. Tail is masked MSE of final floor(H/4)=3 steps. Retain native weighted RMSE.'),
    'mujoco': Protocol((0,1,2,3,4), 32, 6, 100, 8, .0007, 10,
        {'mse': 1., 'nll': .01, 'floor': 5., 'calib': .02, 'ptg': .02},
        181574, (.001, .0002, 0., .001, .003), clip=None,
        input_len=50, train_horizon=10, test_horizon=10, missing_rate=.30,
        status='full protocol pending; prior 12-run pilot is not equivalent',
        notes='30% removal is the planned setting. Original floor and calibration definitions and clipping must be verified; clip=None is not evidence of no clipping.'),
    'player_trajectory': Protocol(REG_SEEDS, 8, 2, 10, 8, .00045, 5,
        {'base': 1., 'nll': .01, 'ptg': 1.}, 173255, M4_PTG,
        input_len=30, train_horizon=15, test_horizon=30,
        notes='Use two autoregressive 15-step blocks at test and native original-scale RMSE.'),
    'human_activity': Protocol(IRREG_SEEDS, 32, 4, 30, 4, .00002, 8,
        {'base': 1., 'nll': .001, 'ptg': 1.}, 179670,
        (.0002, .00005, 0., .0001, .004), clip=.3,
        notes='Final fine-tuning stage; adapter must preserve initialization and data protocol.'),
    'mimic_iii': Protocol(IRREG_SEEDS, 8, 2, 20, 16, .0003, 10,
        {'base': 1., 'nll': .001, 'ptg': 1.}, 413894,
        (.0005, .00001, .00001, .001, .00001),
        scheduler_factor=.8, scheduler_patience=3),
    'ushcn': Protocol(IRREG_SEEDS, 8, 2, 70, 8, .0005, 12,
        {'base': 1., 'nll': .00003, 'ptg': 1.}, 351780, M4_PTG,
        notes='NLL weight is multiplied by original warmup factor; tail weight is zero.'),
}


@dataclass
class Forecast:
    mu: Tensor
    logvar: Tensor
    target: Tensor
    mask: Optional[Tensor] = None


def checked(f: Forecast, expected_k: Optional[int] = None):
    mu, lv, y = f.mu, f.logvar, f.target
    if mu.ndim < 3 or mu.shape != lv.shape or mu.shape[1:] != y.shape:
        raise ValueError('Expected [K,B,...] means/logvars and [B,...] targets.')
    if expected_k is not None and mu.shape[0] != expected_k:
        raise ValueError(f'Expected K={expected_k}, got {mu.shape[0]}')
    if mu.shape[0] < 1 or not (mu.device == lv.device == y.device):
        raise ValueError('Components and targets must have a common device.')
    mask = torch.ones_like(y, dtype=torch.bool) if f.mask is None else f.mask
    if mask.shape != y.shape or mask.device != y.device:
        raise ValueError('Adapter must align the mask exactly to target shape/device.')
    if mask.dtype != torch.bool:
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError('Non-binary observation mask.')
        mask = mask.bool()
    if not mask.any():
        raise ValueError('No observed target in this batch.')
    if not (torch.isfinite(mu[:, mask]).all() and torch.isfinite(lv[:, mask]).all()
            and torch.isfinite(y[mask]).all()):
        raise ValueError('Nonfinite observed target or forecast.')
    # Sanitize missing entries BEFORE nonlinear operations, including backward.
    mu = torch.where(mask.unsqueeze(0), mu, 0.)
    lv = torch.where(mask.unsqueeze(0), lv, 0.)
    y = torch.where(mask, y, 0.)
    return mu, lv, y, mask


def install_live_mc(model_class, mean_name='pred_stack', logvar_name='logvar_stack'):
    """Expose graph-connected MC samples in a compatible native forecasting method.

    The inspected Crypto/Weekly versions use pred_stack/logvar_stack; Daily uses
    final_pred_stack/final_logvar_stack after the residual transform. This helper
    deliberately fails on other method layouts. Check returned predictions equal
    the captured component mean before using it. It changes no source files and
    adds no model parameters. Set native mc_samples_train/eval in the adapter.
    """
    if not (mean_name.isidentifier() and logvar_name.isidentifier()):
        raise ValueError('Expected local variable identifiers.')
    original = model_class.forecasting
    if getattr(original, '_live_mc_installed', False):
        raise ValueError('Live MC capture already installed.')
    if original.__closure__:
        raise ValueError('Forecasting has a closure; adapt the original method explicitly.')
    source = textwrap.dedent(inspect.getsource(original))
    lines = source.splitlines()
    mean_anchor = f'self.last_pred_samples = {mean_name}.detach()'
    lv_anchor = f'self.last_logvar_samples = {logvar_name}.detach()'
    hits = [i for i,line in enumerate(lines) if line.strip() == mean_anchor]
    if len(hits) != 1 or sum(line.strip() == lv_anchor for line in lines) != 1:
        raise ValueError('Expected unique native MC detachment anchors; inspect the method.')
    i = hits[0]
    indent = lines[i][:len(lines[i])-len(lines[i].lstrip())]
    lines[i:i] = [indent+f'self.live_pred_samples = {mean_name}',
                  indent+f'self.live_logvar_samples = {logvar_name}']
    namespace = {}
    exec(compile('\n'.join(lines), '<live_mc_capture>', 'exec'), original.__globals__, namespace)
    patched = namespace[original.__name__]
    patched._live_mc_installed = True
    model_class.forecasting = patched
    return original


def captured_forecast(model, target, mask, prediction=None):
    """Use after a native forecasting call with the final aligned target/mask."""
    f = Forecast(model.live_pred_samples, model.live_logvar_samples, target, mask)
    mu, _, _, observed = checked(f)
    if prediction is not None:
        if prediction.shape != target.shape:
            raise ValueError('Align native prediction before comparing to MC mean.')
        torch.testing.assert_close(prediction[observed], mu.mean(0)[observed], rtol=1e-5, atol=1e-6)
    return f


def objective_losses(f: Forecast, expected_k: Optional[int] = None):
    """Component-average NLL and joint finite-mixture NLL, identical reduction."""
    mu, lv, y, mask = checked(f, expected_k)
    if mu.dtype in (torch.float16, torch.bfloat16):
        mu, lv, y = mu.float(), lv.float(), y.float()
    # Clamping log variance before exp is equivalent to flooring variance and
    # avoids log(exp(lv)) underflow. Nonfinite upper values fail explicitly.
    lv = lv.clamp_min(math.log(VAR_FLOOR))
    var = lv.exp()
    if not torch.isfinite(var).all():
        raise ValueError('Nonfinite predictive variance.')
    lp = -.5 * ((mu - y.unsqueeze(0)).square() / var + lv + LOG_2PI)
    lp = torch.where(mask.unsqueeze(0), lp, 0.)
    counts = mask.flatten(1).sum(1)
    valid = counts > 0
    logp = lp.flatten(2).sum(-1)[:, valid]
    counts = counts[valid].to(logp.dtype)
    cond = -(logp / counts.unsqueeze(0)).mean()
    mix = -((torch.logsumexp(logp, dim=0) - math.log(mu.shape[0])) / counts).mean()
    if not (torch.isfinite(cond) and torch.isfinite(mix)):
        raise ValueError('Nonfinite objective.')
    return cond, mix


def compose_loss(protocol: Protocol, terms: Mapping[str, Tensor], nll: Tensor):
    """Retain all native nonprobabilistic terms; replace only probabilistic term."""
    total = nll.new_zeros(())
    for name, coefficient in protocol.weights.items():
        if name == 'nll':
            term = nll
            if 'warmup' in terms:
                warmup = float(terms['warmup'])
                if not 0 <= warmup <= 1:
                    raise ValueError('Invalid warmup factor.')
                coefficient *= warmup
            elif protocol is PROTOCOLS['ushcn']:
                raise ValueError('USHCN requires the original NLL warmup schedule.')
        else:
            if name not in terms:
                raise KeyError(f'Original loss term required: {name}')
            term = terms[name]
        if not isinstance(term, Tensor) or term.ndim != 0 or not torch.isfinite(term):
            raise ValueError(f'Invalid scalar loss term: {name}')
        total = total + coefficient * term
    return total


def masked_mean(value: Tensor, mask: Tensor):
    if not mask.any():
        raise ValueError('Empty mask.')
    return value[mask].mean()


def regular_forecast_terms(dataset: str, f: Forecast, ptg: Tensor,
                           native_smape_normalized: Optional[Tensor] = None):
    """Known deterministic terms for M4 Daily/Weekly and Crypto only.

    Use original loss outputs instead if the native reductions differ. Daily
    normalized sMAPE MUST come from the original runner; no guessed formula.
    """
    mu, _, y, mask = checked(f)
    sq = (mu.mean(0) - y).square()
    mse = masked_mean(sq, mask)
    if dataset == 'crypto':
        if y.ndim != 3:
            raise ValueError('Crypto requires [B,H,D] targets.')
        length = max(1, y.shape[-2] // 4)
        tail = masked_mean(sq[..., -length:, :], mask[..., -length:, :])
        return {'mse': mse, 'tail': tail, 'ptg': ptg}
    if dataset in ('m4_daily', 'm4_weekly'):
        terms = {'base': mse + .03 * masked_mean(sq.square(), mask), 'ptg': ptg}
        if dataset == 'm4_daily':
            if native_smape_normalized is None:
                raise ValueError('Daily requires original differentiable sMAPE / 100.')
            terms['smape_normalized'] = native_smape_normalized
        return terms
    raise ValueError('Use the original dataset-specific loss terms.')


def gaussian_abs(d: Tensor, s: Tensor):
    z = d / s
    return s * math.sqrt(2 / math.pi) * torch.exp(-.5 * z.square()) + d * torch.erf(z / math.sqrt(2))


class MixtureMetrics:
    """Streaming scalar marginal mixture metrics, weighted by observed count."""
    def __init__(self, k: int, chunk: int = 128):
        if k < 1 or chunk < 1:
            raise ValueError('Invalid sampling budget/chunk.')
        self.k, self.chunk, self.n, self.batches = k, chunk, 0, 0
        self.sums: dict[str, float] = {}

    def add(self, name, x):
        s = float(x.sum())
        if not math.isfinite(s):
            raise ValueError(f'Nonfinite metric: {name}')
        self.sums[name] = self.sums.get(name, 0.) + s

    @torch.no_grad()
    def update(self, f: Forecast):
        mu, lv, y, mask = checked(f, self.k)
        mu, lv, y = mu[:, mask].double(), lv[:, mask].double(), y[mask].double()
        var = lv.exp().clamp_min(VAR_FLOOR)
        mean = mu.mean(0)
        ut, uv = mu.var(0, unbiased=False), var.mean(0)
        self.add('mse', (mean-y).square())
        self.add('mae', (mean-y).abs())
        self.add('u_temporal', ut)
        self.add('u_value', uv)
        self.add('u_total', ut+uv)
        lp = -.5 * ((mu-y).square()/var + var.log() + LOG_2PI)
        self.add('marginal_nll', -(torch.logsumexp(lp, 0) - math.log(self.k)))
        pit = (.5 * (1 + torch.erf((y-mu)/(var.sqrt()*math.sqrt(2))))).mean(0)
        self.add('pit_mean', pit)
        for level in COVERAGES:
            a = (1-level/100)/2
            self.add(f'coverage{level}', ((pit >= a) & (pit <= 1-a)).double())
        for start in range(0, y.numel(), self.chunk):
            m, v, t = mu[:, start:start+self.chunk], var[:, start:start+self.chunk], y[start:start+self.chunk]
            first = gaussian_abs(m-t, v.sqrt()).mean(0)
            second = gaussian_abs(m[:,None,:]-m[None,:,:], (v[:,None,:]+v[None,:,:]).sqrt()).mean((0,1))
            crps = first - .5*second
            if (crps < -1e-10).any():
                raise ValueError('Negative CRPS beyond rounding tolerance.')
            self.add('crps', crps.clamp_min(0))
        self.n += y.numel()
        self.batches += 1

    def finish(self):
        if not self.n:
            raise ValueError('No evaluation observations.')
        m = {key: value/self.n for key, value in self.sums.items()}
        m['rmse'] = math.sqrt(m['mse'])
        m['calibration_error'] = sum(abs(m[f'coverage{p}']-p/100) for p in COVERAGES)/len(COVERAGES)
        m['temporal_ratio_percent'] = 100*m['u_temporal']/m['u_total']
        if not math.isclose(m['u_total'], m['u_temporal']+m['u_value'], rel_tol=1e-8, abs_tol=1e-14):
            raise ValueError('Uncertainty decomposition mismatch.')
        m['scalar_observations'] = self.n
        return m


def seed_all(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path: Path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_key(dataset, objective, k, seed):
    return Path(dataset) / objective / f'K{k}_seed{seed}'


def iter_limited(loader, limit):
    return itertools.islice(loader, limit) if limit is not None else iter(loader)


@torch.no_grad()
def evaluate(adapter, protocol, split, epoch, limit=None, collect=False):
    adapter.model.eval()
    metrics = MixtureMetrics(protocol.k_eval) if collect else None
    num = den = 0.
    batches = 0
    for batch in iter_limited(adapter.loader(split, epoch), limit):
        f = adapter.forecast(batch, protocol.k_eval, split, epoch)
        checked(f, protocol.k_eval)
        if protocol.test_horizon is not None and split == 'test':
            if f.target.ndim < 3 or f.target.shape[-2] != protocol.test_horizon:
                raise ValueError('Unexpected test horizon; preserve benchmark rollout.')
        a, b = adapter.selection_parts(batch, f)
        a, b = float(a), float(b)
        if not (math.isfinite(a) and math.isfinite(b) and b >= 0):
            raise ValueError('Invalid native metric components.')
        num += a
        den += b
        batches += 1
        if metrics is not None:
            metrics.update(f)
    if not batches or den <= 0:
        raise ValueError('Empty evaluation.')
    metric = num/den
    if adapter.selection_root:
        metric = math.sqrt(metric)
    if not math.isfinite(metric):
        raise ValueError('Nonfinite selection metric.')
    return metric, metrics.finish() if metrics else None, batches


def train_run(adapter, protocol, dataset, objective, k, seed, out, mode):
    """Reference driver. A real benchmark requires the original adapter."""
    model = adapter.model
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('No trainable parameters.')
    if mode == 'full' and protocol.clip is None and not hasattr(adapter, 'clip_gradients'):
        raise ValueError('Unverified clipping: adapter must supply original clip_gradients().')
    optimizer = (adapter.optimizer() if hasattr(adapter,'optimizer') else
                 torch.optim.AdamW(params, lr=protocol.lr, weight_decay=protocol.weight_decay))
    scheduler = (adapter.scheduler(optimizer) if hasattr(adapter,'scheduler') else
                 torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                    factor=protocol.scheduler_factor, patience=protocol.scheduler_patience))
    epochs = 1 if mode == 'e2e' else protocol.epochs
    train_limit = 16 if mode == 'e2e' else protocol.train_cap
    eval_limit = 8 if mode == 'e2e' else None
    initial = {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    manifest = [(n, list(p.shape), p.numel()) for n,p in model.named_parameters() if p.requires_grad]
    atomic_json(out/'parameter_manifest.json', manifest)
    best, best_epoch, stale, calls, updates = math.inf, -1, 0, 0, 0
    history = []
    for epoch in range(epochs):
        if hasattr(adapter,'before_epoch'):
            adapter.before_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pending, losses = 0, []

        def step(n):
            nonlocal updates
            # Normalize by actual accumulation count, including final remainder.
            for p in params:
                if p.grad is not None:
                    p.grad.div_(n)
            if hasattr(adapter,'clip_gradients'):
                adapter.clip_gradients(params)
            elif protocol.clip is not None:
                torch.nn.utils.clip_grad_norm_(params, protocol.clip, error_if_nonfinite=True)
            if not any(p.grad is not None for p in params):
                raise RuntimeError('No parameter gradients.')
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
                raise RuntimeError('Nonfinite parameter gradient.')
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        for batch_idx, batch in enumerate(iter_limited(adapter.loader('train',epoch), train_limit)):
            f = adapter.forecast(batch, k, 'train', epoch)
            if not (f.mu.requires_grad and f.logvar.requires_grad):
                raise RuntimeError('MC components are detached from training graph.')
            cond, mix = objective_losses(f, k)
            if float(mix.detach()) > float(cond.detach()) + 1e-6*max(1,abs(float(cond.detach()))):
                raise RuntimeError('Jensen inequality violation.')
            terms = adapter.loss_terms(batch, f, epoch, batch_idx)
            loss = compose_loss(protocol, terms, cond if objective == 'conditional' else mix)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss.')
            loss.backward()
            pending += 1
            calls += 1
            losses.append(float(loss.detach()))
            if pending == protocol.accumulation:
                step(pending)
                pending = 0
        if pending:
            step(pending)
        if not losses:
            raise ValueError('Empty training epoch.')
        val, _, val_batches = evaluate(adapter, protocol, 'validation', epoch, eval_limit)
        if scheduler is not None:
            scheduler.step(val)
        history.append({'epoch':epoch+1, 'loss':statistics.mean(losses), 'validation':val,
                        'training_batches':len(losses), 'validation_batches':val_batches})
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        if val < best:
            best, best_epoch, stale = val, epoch, 0
            tmp = out/'best.pt.tmp'
            torch.save({'epoch':epoch, 'model_state_dict':model.state_dict(), 'validation':val}, tmp)
            tmp.replace(out/'best.pt')
        else:
            stale += 1
        atomic_json(out/'history.json', history)
        if stale >= protocol.patience:
            break
    if best_epoch < 0:
        raise RuntimeError('No selected checkpoint.')
    checkpoint = torch.load(out/'best.pt', map_location=params[0].device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    changed = sum(not torch.equal(p.detach().cpu(), initial[n]) for n,p in model.named_parameters() if n in initial)
    if not changed or not updates:
        raise RuntimeError('No updated parameters in selected checkpoint.')
    split = 'validation' if mode == 'e2e' else 'test'
    native_metric, metrics, batches = evaluate(adapter, protocol, split, best_epoch, eval_limit, collect=True)
    native_name = adapter.selection_name
    if native_name in metrics:
        native_name = 'native_' + native_name
    metrics[native_name] = native_metric
    total_params = sum(p.numel() for p in params)
    result = {'dataset':dataset, 'objective':objective, 'K_train':k, 'K_eval':protocol.k_eval,
              'seed':seed, 'mode':mode, 'evaluation_split':'validation_smoke' if mode=='e2e' else 'test',
              'best_epoch':best_epoch+1, 'validation_metric':best, 'selection_name':native_name,
              'parameters':total_params, 'paper_parameters':protocol.parameters_paper,
              'parameter_difference':total_params-protocol.parameters_paper,
              'training_calls':calls, 'optimizer_updates':updates, 'updated_parameter_tensors':changed,
              'evaluation_batches':batches, 'metric_scale':adapter.metric_scale,
              'checkpoint':'best.pt', 'protocol':asdict(protocol), 'metrics':metrics,
              'implementation_sha256':sha256_file(__file__), 'torch_version':str(torch.__version__)}
    atomic_json(out/'result.json',result)
    return result


def make_adapter(spec, **kwargs):
    module, sep, name = spec.partition(':')
    if not sep or not module or not name:
        raise ValueError('Adapter syntax: module:factory')
    factory = getattr(importlib.import_module(module), name)
    adapter = factory(**kwargs)
    for field in ('model','loader','forecast','loss_terms','selection_parts','selection_name','selection_root','metric_scale'):
        if not hasattr(adapter,field):
            raise TypeError(f'Adapter missing: {field}')
    return adapter


def schedule():
    for dataset,p in PROTOCOLS.items():
        for k in K_VALUES:
            for seed in p.seeds:
                for objective in OBJECTIVES:
                    yield dataset,objective,k,seed


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    """Summarize only complete full-run seed groups. Never count smoke runs."""
    runs, flat, missing = {}, [], []
    for dataset,obj,k,seed in schedule():
        path = root/'full'/run_key(dataset,obj,k,seed)/'result.json'
        if not path.exists():
            missing.append(str(run_key(dataset,obj,k,seed)))
            continue
        r = json.loads(path.read_text())
        p = PROTOCOLS[dataset]
        expected = {'dataset':dataset,'objective':obj,'K_train':k,'K_eval':p.k_eval,
                    'seed':seed,'evaluation_split':'test','mode':'full'}
        if any(r.get(key) != value for key,value in expected.items()):
            raise ValueError(f'Invalid metadata for {run_key(dataset,obj,k,seed)}')
        if not (path.parent/'best.pt').is_file() or not (path.parent/'parameter_manifest.json').is_file():
            raise ValueError('Missing checkpoint or architecture manifest.')
        if r.get('updated_parameter_tensors', 0) <= 0:
            raise ValueError('No updated parameter tensors.')
        if r.get('implementation_sha256') != sha256_file(__file__):
            raise ValueError('Result generated by a different implementation revision.')
        m = r['metrics']
        if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in m.values()):
            raise ValueError('Invalid metric.')
        if m['scalar_observations'] <= 0 or not math.isclose(m['u_total'],m['u_temporal']+m['u_value'],rel_tol=1e-8,abs_tol=1e-14):
            raise ValueError('Invalid observation count or uncertainty decomposition.')
        runs[dataset,obj,k,seed] = r
        flat.append({**expected,'parameters':r['parameters'], 'best_epoch':r['best_epoch'], **m})
    summary, paired = [], []
    for dataset,p in PROTOCOLS.items():
        for k in K_VALUES:
            keys = [(dataset,obj,k,seed) for obj in OBJECTIVES for seed in p.seeds]
            if any(key not in runs for key in keys):
                continue
            group = [runs[key] for key in keys]
            if len({r['parameters'] for r in group}) != 1 or len({r['metric_scale'] for r in group}) != 1:
                raise ValueError('Inconsistent parameter count or metric scale.')
            manifests = {sha256_file(root/'full'/run_key(*key)/'parameter_manifest.json') for key in keys}
            if len(manifests) != 1:
                raise ValueError('Inconsistent parameter architecture manifests.')
            if len({r['metrics']['scalar_observations'] for r in group}) != 1:
                raise ValueError('Inconsistent test observation count.')
            common = set.intersection(*(set(r['metrics']) for r in group)) - {'scalar_observations'}
            for metric in sorted(common):
                a = [runs[dataset,'conditional',k,s]['metrics'][metric] for s in p.seeds]
                b = [runs[dataset,'mixture',k,s]['metrics'][metric] for s in p.seeds]
                am,bm = statistics.mean(a),statistics.mean(b)
                summary.append({'dataset':dataset,'K_train':k,'K_eval':p.k_eval,'metric':metric,
                    'n_seeds':len(a),'conditional_mean':am,'conditional_std':statistics.stdev(a),
                    'mixture_mean':bm,'mixture_std':statistics.stdev(b),
                    'change_percent':100*(bm-am)/abs(am) if am else None,
                    'absolute_difference':bm-am})
                for seed,av,bv in zip(p.seeds,a,b):
                    paired.append({'dataset':dataset,'K_train':k,'seed':seed,'metric':metric,
                        'conditional':av,'mixture':bv,'difference':bv-av,'ratio':bv/av if av else None})
    out = root/'summary'
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'all_runs.csv',flat)
    write_csv(out/'paper_summary.csv',summary)
    write_csv(out/'paired_comparisons.csv',paired)
    atomic_json(out/'paper_summary.json',summary)
    atomic_json(out/'progress.json',{'complete':len(runs),'expected':len(list(schedule())),'missing':missing})
    print(f'Validated {len(runs)}/{len(list(schedule()))} full results; {len(summary)} complete-group metric rows.')


def self_test():
    """Synthetic numerical and one-epoch reference-driver test; never a benchmark."""
    seed_all(123)
    y = torch.tensor([[[.2],[.7]],[[1.],[float('nan')]]],dtype=torch.float64)
    mask = torch.isfinite(y)
    mu = nn.Parameter(torch.randn(4,2,2,1,dtype=torch.float64))
    lv = nn.Parameter(torch.randn_like(mu)*.1)
    for k in (1,2,4):
        c,m = objective_losses(Forecast(mu[:k],lv[:k],y,mask),k)
        assert m <= c + 1e-12
        if k == 1:
            torch.testing.assert_close(c,m)
        for obj in (c,m):
            g = torch.autograd.grad(obj,(mu,lv),retain_graph=True)
            assert all(torch.isfinite(x).all() and x.abs().sum()>0 for x in g)
            assert all((x[:,1,1,:]==0).all() for x in g)
    meter=MixtureMetrics(1)
    meter.update(Forecast(torch.zeros(1,1,1),torch.zeros(1,1,1),torch.zeros(1,1)))
    m=meter.finish()
    assert abs(m['marginal_nll']-.5*LOG_2PI)<1e-10
    assert abs(m['crps']-(math.sqrt(2)-1)/math.sqrt(math.pi))<1e-10
    assert m['u_temporal']==0 and m['u_value']==1 and m['pit_mean']==.5
    assert len(list(schedule())) == 144 and len(set(schedule()))==144

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.mean=nn.Parameter(torch.tensor(.1))
            self.geometry=nn.Parameter(torch.tensor(.2))
            self.logvar=nn.Parameter(torch.tensor(-.5))
    class ToyAdapter:
        selection_name='weighted_rmse'
        selection_root=True
        metric_scale='synthetic unitless; not a benchmark'
        def __init__(self):
            self.model=Toy()
            self.seen=[]
        def loader(self, split, epoch):
            self.seen.append(split)
            if split=='test':
                raise AssertionError('E2E must never access test.')
            return [torch.ones(1,15,1)*(.25+i*.001) for i in range(16 if split=='train' else 8)]
        def forecast(self,batch,k,split,epoch):
            geom=torch.linspace(-1,1,k).reshape(k,1,1,1)
            mu=(self.model.mean+self.model.geometry*geom).expand(k,*batch.shape)
            lv=self.model.logvar.expand_as(mu)
            return Forecast(mu,lv,batch)
        def loss_terms(self,batch,f,epoch,step):
            return regular_forecast_terms('crypto',f,self.model.geometry.square()*.01)
        def selection_parts(self,batch,f):
            return (f.mu.mean(0)-batch).square().sum(),batch.numel()
    with tempfile.TemporaryDirectory() as tmp:
        for k in K_VALUES:
            for obj in OBJECTIVES:
                adapter=ToyAdapter()
                out=Path(tmp)/f'{obj}_{k}'
                out.mkdir()
                r=train_run(adapter,PROTOCOLS['crypto'],'crypto',obj,k,2021,out,'e2e')
                assert r['training_calls']==16 and r['optimizer_updates']==2
                assert r['evaluation_split']=='validation_smoke' and r['metrics']['scalar_observations']==120
                assert r['updated_parameter_tensors']>0 and 'test' not in adapter.seen
                assert (out/'result.json').exists()
    print('PASS: K=1 equivalence, Jensen, gradients, masking, analytic CRPS, 144-run plan, four synthetic E2E cases.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('self-test')
    plan=sub.add_parser('plan')
    plan.add_argument('--json',type=Path)
    summary=sub.add_parser('summarize')
    summary.add_argument('--output',type=Path,default=Path('results'))
    run=sub.add_parser('run')
    run.add_argument('--dataset',choices=PROTOCOLS,required=True)
    run.add_argument('--objective',choices=OBJECTIVES,required=True)
    run.add_argument('--k-train',type=int,choices=K_VALUES,required=True)
    run.add_argument('--seed',type=int,required=True)
    run.add_argument('--adapter',required=True)
    run.add_argument('--data-root',type=Path,required=True)
    run.add_argument('--output',type=Path,default=Path('results'))
    run.add_argument('--mode',choices=('e2e','full'),default='e2e')
    run.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    if args.command=='self-test':
        self_test()
    elif args.command=='plan':
        data={'total_runs':len(list(schedule())), 'datasets':{d:{**asdict(p),'planned_runs':4*len(p.seeds)} for d,p in PROTOCOLS.items()},
              'runs':[{'dataset':d,'objective':o,'K_train':k,'seed':s} for d,o,k,s in schedule()]}
        if args.json:
            atomic_json(args.json,data)
        for d,p in PROTOCOLS.items():
            print(f'{d:20s} {4*len(p.seeds):3d} runs | K_eval={p.k_eval:2d} | {p.status}')
        print(f'Total planned full runs: {data["total_runs"]}')
    elif args.command=='summarize':
        summarize(args.output)
    else:
        p=PROTOCOLS[args.dataset]
        if args.seed not in p.seeds:
            parser.error('Seed not in the specified dataset protocol.')
        if not args.data_root.exists():
            parser.error('Data root does not exist.')
        device=torch.device(args.device)
        if device.type=='cuda' and not torch.cuda.is_available():
            parser.error('CUDA not available.')
        seed_all(args.seed)
        adapter=make_adapter(args.adapter,dataset=args.dataset,protocol=p,seed=args.seed,device=device,data_root=args.data_root)
        out=args.output/args.mode/run_key(args.dataset,args.objective,args.k_train,args.seed)
        # Refuse to overwrite existing results or partial runs.
        out.mkdir(parents=True,exist_ok=False)
        r=train_run(adapter,p,args.dataset,args.objective,args.k_train,args.seed,out,args.mode)
        print(json.dumps(r,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
