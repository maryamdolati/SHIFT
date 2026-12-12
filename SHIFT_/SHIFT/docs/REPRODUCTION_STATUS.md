# Reproduction status

This is an edited source snapshot, not an attestation of the code used to generate the manuscript results. The native operator and vendored original KRNO model and data loader sources are unmodified. The local `krno_reference` and `krno_warp` arms are controls, not the complete official benchmark-specific KRNO training pipeline.

## Remaining requirements

- Obtain the original MuJoCo `datasets.mujoco.get_data_krno` implementation and per-seed data/missingness exports. Do not replace it with arbitrary resampling.
- Recover the original SHIFT settings listed in `required_original_settings`, the Activity pretraining/fine-tuning configuration and checkpoints, and the selected native Quarterly configuration and seeds. The registry retains unresolved blockers.
- `shift_objective_ablation.py` requires a benchmark-specific adapter connected to the original runners; no such adapter was supplied. Do not substitute a synthetic adapter and report its results as benchmark results.
- Historical shell launchers require local workspace paths and original experiment scripts/checkpoints. They have been path-parameterized, not verified as standalone or executed. Some write generated scripts and outputs to the supplied workspace. Use a disposable experiment workspace.
- The native scripts may evaluate test data within their original training loops. A native command is not a validation-only runner just because the SHIFT `--test` flag is absent. Do not use native test metrics to tune SHIFT.
- The irregular exporter retains native split/chunking and batch-size-one collate and skips examples with fewer than two input or output times, as the native loops do. Opaque random per-record labels maintain within-export group equality; export hashes can differ across independent exports. The prepared arrays and manifests remain restricted and must not be distributed. Matching eligible examples does not prove identical training update schedules.
- Default local architecture is now `krno_warp`, the paired control. Always specify `--architecture shift` for full SHIFT. The paper launcher already selects the architecture explicitly.
- Shallow Water native rollout requires an explicitly supplied validation-selected checkpoint; the upstream historical default checkpoint is not assumed to exist or be optimal.
- Original source attribution is retained. No author identity list was supplied, so manual double-blind review is still required. Never share generated run plans, audit logs, prepared datasets, checkpoints, or private absolute paths.

The supplied manuscript describes USHCN's 24-month history and one-month forecast, Player Trajectory's 15-step training block and 30-step recursive test, and M4's 5% Quarterly / 10% Weekly and Daily validation fractions. Historical execution of these protocols has not been verified.
