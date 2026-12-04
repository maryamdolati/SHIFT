# SHIFT — HPC source export kit

This is not the complete executed repository. Only two Python files were available in the conversation: `starter_sources/activity_fast.py` (uploaded dataset-specific source, compare with the executed file) and `reference_only/shift_objective_ablation.py` (consolidated reference implementation, not the exact executed suite). The other original files are on HPC.

To create the full source snapshot, transfer `export_executed_code.py` to the HPC and run:

```bash
python3 export_executed_code.py \
  --work /nfs/hpc/share/pourmans/SHIFT_reviewer_remaining \
  --src /nfs/stak/users/pourmans/mona \
  --output /nfs/hpc/share/pourmans/SHIFT_executed_code.zip
```

No GPU, training, or dependency installation is required. The exporter copies existing source bytes and selected aggregate CSVs, records SHA-256 hashes, and lists missing expected filenames. It does not prove the current source bytes were exactly those used at execution. Compare run metadata on HPC before publication. Review all files for sensitive paths, credentials and license compliance; data, checkpoints and raw logs are excluded by the exporter. Some scripts under excluded directories or outside the known roots may require manual addition.
