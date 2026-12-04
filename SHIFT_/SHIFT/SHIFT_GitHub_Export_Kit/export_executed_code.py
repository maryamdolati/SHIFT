#!/usr/bin/env python3
"""Collect existing source snapshots without training, installing or altering them."""
import argparse
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from datetime import datetime, timezone

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--work', required=True, type=Path, help='Experiment workspace')
p.add_argument('--src', required=True, type=Path, help='Source workspace')
p.add_argument('--output', type=Path, default=Path('SHIFT_executed_code.zip'))
a = p.parse_args()
work, src = a.work.resolve(), a.src.resolve()
assert work.is_dir(), work
assert src.is_dir(), src
roots = [(work, 'experiments'), (src/'ShiftingTime', 'sources/ShiftingTime'),
         (src/'SHIFT_KRNO_Paper_Protocol_Only', 'sources/SHIFT_KRNO_Paper_Protocol_Only'),
         (src/'external'/'ShiftingTime', 'sources/external/ShiftingTime')]
# Deliberately omit data, trained models, personal environment files and raw logs.
prune = {'.git', '.hg', '.svn', '__pycache__', '.ipynb_checkpoints', '.venv',
         'venv', 'env', 'envs', 'conda_envs', 'site-packages', 'node_modules',
         'wandb', 'tensorboard', 'checkpoints', 'ckpts', 'weights', 'runs',
         'fast_runs', 'logs', 'outputs', 'results', 'raw', 'processed', 'data',
         'datasets', 'review_data', 'reviewer_prepared_data',
         'build', 'dist', 'cache', 'tmp', 'temp'}
# Include data-generation Python code even in benchmark dataset directories named
# 'dataset' (singular); never include binary or tabular data.
code_ext = {'.py', '.sh', '.bash', '.sbatch', '.slurm', '.c', '.cpp', '.h', '.hpp', '.cu', '.cuh', '.m', '.R', '.r', '.jl'}
config_names = {'pyproject.toml', 'setup.cfg', 'requirements.txt', 'requirements-dev.txt',
                'environment.yml', 'environment.yaml', 'conda.yml', 'conda.yaml',
                'Makefile', 'Dockerfile', '.gitignore'}
# Metadata explicitly allowlisted; no arbitrary JSON containing sample IDs, paths or data.
summary_names = {'paper_summary.csv', 'paired_comparisons.csv', 'objective_interactions.csv', 'calibration_effects.csv', 'improvements.csv'}
expected = [
    'activity_fast.py', 'mimic_fast.py', 'ushcn_fast.py', 'trajectory_fast.py',
    'daily_objective_wrapper.py', 'weekly_objective_wrapper.py', 'weekly_training_wrapper.py',
    'weekly_runtime.py', 'crypto_full_wrapper.py', 'crypto_full_runtime.py',
    'traj_data_gen_reconstructed.py', 'mc_stability.py', 'mc_stability_resume.py', 'capacity_matched.py', 'factorial.py',
    'calibration_robustness.py', 'run_paper_protocols.py', 'KRNO_PTG_mimic.py',
    'KRNO_PTG_ushcn.py', 'run_models_traj_ptg.py', 'KRNO_PTG_crypto.py',
    'KRNO_PTG_daily.py', 'KRNO_PTG.py', 'run_models_new_ptg.py',
]
manifest, skipped, missing_roots = [], [], []
seen = set()
# Flag obvious credential-like assignments instead of silently publishing them.
secret = re.compile(rb'(?im)^\s*(?:export\s+)?(?:[A-Z_]*(?:API_KEY|ACCESS_TOKEN|SECRET_KEY|PASSWORD|PRIVATE_KEY)[A-Z_]*)\s*=\s*[\"\']?[^\s\"\'\x24\x7b#][^\r\n]{7,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----')
output = a.output.expanduser().resolve()
output.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for root, prefix in roots:
        if not root.is_dir():
            missing_roots.append(prefix)
            continue
        for base, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d.lower() not in prune and not d.startswith('.') and not d.lower().startswith(('conda_env', 'venv-', 'venv_', 'checkpoint-', 'checkpoint_')) and not (Path(base)/d).is_symlink())
            for name in sorted(files):
                path = Path(base)/name
                rel = path.relative_to(root).as_posix()
                arc = f'{prefix}/{rel}'
                if path.is_symlink() or name.startswith('.') and name != '.gitignore':
                    continue
                if arc in seen:
                    continue
                low = name.lower()
                take = path.suffix in code_ext or name in config_names or low.startswith(('license', 'licence', 'copying', 'notice', 'readme')) and (path.suffix.lower() in ('', '.md', '.txt', '.rst')) or name in summary_names
                if not take:
                    continue
                try:
                    if path.stat().st_size > 10*1024*1024:
                        skipped.append({'path':arc,'reason':'larger than 10 MiB; inspect manually'})
                        continue
                    content = path.read_bytes()
                except OSError as e:
                    skipped.append({'path':arc,'reason':type(e).__name__})
                    continue
                if b'\0' in content or secret.search(content):
                    skipped.append({'path':arc,'reason':'binary or possible credential; inspect manually'})
                    continue
                z.writestr('SHIFT/'+arc, content)
                seen.add(arc)
                manifest.append({'path':arc,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
    names = {Path(e['path']).name for e in manifest}
    missing = [n for n in expected if n not in names]
    report = {'created_utc':datetime.now(timezone.utc).isoformat(), 'source_snapshot_not_execution_attestation':True, 'files':manifest, 'missing_expected_filenames':missing, 'missing_roots':missing_roots, 'skipped_for_review':skipped}
    z.writestr('SHIFT/SOURCE_MANIFEST.json', json.dumps(report, indent=2)+'\n')
    z.writestr('SHIFT/README_EXPORT.md', '''# SHIFT source snapshot\n\nExisting HPC source files are copied byte-for-byte. This snapshot includes the objective-sensitivity, MC inference, capacity-matched, factorial, and available calibration scripts, as well as relevant source trees and selected aggregate result CSVs. No training is performed. The presence of a script does not establish that its experiment finished. Inspect SOURCE_MANIFEST.json for missing expected scripts and skipped files. Some scripts may have been edited since execution; compare SHA-256 with run metadata before claiming exact execution provenance.\n\n## Before publication\n\nReview code for credentials, usernames, absolute HPC paths, restricted material and third-party licensing. The automated screen is not a guarantee of anonymity or safety. Preserve upstream notices. Do not upload patient/benchmark data, model weights, raw logs or per-sample results. Check original data access terms, especially MIMIC-III.\n\n## Reproduction\n\nThe original scripts rely on dataset-specific runners, native model definitions, preprocessed data, and in some cases prior checkpoints. Set paths and dependencies for your own environment. The directory layout preserves paths relative to each captured root, not the original absolute HPC paths. This export does not make the code portable automatically and has not rerun any benchmark. The actual run manifests and checkpoints remain on HPC.\n''')
    z.writestr('SHIFT/.gitignore', '__pycache__/\n*.pyc\n.env\n.env.*\n*.pt\n*.pth\n*.ckpt\n*.npy\n*.npz\n*.pkl\n*.h5\n*.hdf5\n*.log\ndata/\ndatasets/\nconda_envs/\nwandb/\n')
with zipfile.ZipFile(output) as z:
    assert z.testzip() is None
print('ZIP:', output)
print('FILES:', len(manifest))
print('MISSING EXPECTED FILENAMES:', missing)
print('MISSING SOURCE ROOTS:', missing_roots)
print('SKIPPED FOR REVIEW:', len(skipped))
print('SHA256:', hashlib.sha256(output.read_bytes()).hexdigest())
print('Review SOURCE_MANIFEST.json before publishing.')
