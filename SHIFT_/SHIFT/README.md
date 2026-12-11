## Datasets and Data Preparation

SHIFT is evaluated on eight benchmark datasets. The data sources and preparation procedures below are based on the [KRNO (ShiftingTime) benchmark implementation](https://github.com/srinathdama/ShiftingTime), with upstream datasets from t-PatchGNN, Stable Neural SDEs, KNF, and LOCA. Use the original benchmark data and splits rather than independently resampling the datasets when reproducing comparisons.

### Dataset download links

| Dataset | Download / source | Required data |
| --- | --- | --- |
| MIMIC-III | [PhysioNet: MIMIC-III-Ext-tPatchGNN v1.0.0](https://physionet.org/content/mimic-iii-ext-tpatchgnn/1.0.0/) | `mimic.pt` (credentialed access) |
| USHCN | [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN) | `ushcn.pt` |
| Human Activity | [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN) | `data.pt` |
| MuJoCo | [Stable Neural SDEs: mujoco.npy](https://github.com/yongkyung-oh/Stable-Neural-SDEs/blob/main/benchmark_forecasting/datasets/mujoco.npy) | `mujoco.npy` |
| Crypto | [Kaggle: G-Research Crypto Forecasting](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data) | `train.csv`, `asset_details.csv` |
| Player Trajectory | [Preprocessed KNF data](https://drive.google.com/drive/folders/1N_wo1I7G62HgML5yL4FTEzbfekh4vZ?usp=sharing) | `train.npy`, `test.npy` |
| M4 | [M4 Competition](https://github.com/Mcompetitions/M4-methods) | `train.npy`, `test.npy` (generated from CSVs) |
| Shallow Water | [LOCA](https://github.com/PredictiveIntelligenceLab/LOCA) / [data archive](https://drive.google.com/file/d/1UyjKnsL15FUHESO4rUt3Hg_CkFlxoCPz/view?usp=sharing) | `train_SW.npz`, `test_SW.npz` |

The paths and commands below refer to the original KRNO repository layout. Adapt the dataset roots to the corresponding SHIFT configuration if they differ. To obtain the reference preprocessing scripts:

```bash
git clone https://github.com/srinathdama/ShiftingTime.git
cd ShiftingTime
git checkout 3f9be2a074c9c00a6f8bdb2ba8fb338e518838d5
```

### 1. MIMIC-III

Download the processed benchmark from [PhysioNet](https://physionet.org/content/mimic-iii-ext-tpatchgnn/1.0.0/). Access requires PhysioNet credentialing, the specified training, and acceptance of the Data Use Agreement. Do not redistribute restricted clinical data.

Place `mimic.pt` in:

```text
experiments/scripts/irregular_time_series/data/mimic/processed/mimic.pt
```

Alternatively, authorized users can obtain `full_dataset.csv` and place it in `data/mimic/raw/` under the same irregular-time-series directory; the original loader converts it to `mimic.pt`. Prefer the released processed file for benchmark reproduction.

### 2. USHCN

Obtain the processed USHCN benchmark from [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN). Place the file in:

```text
experiments/scripts/irregular_time_series/data/ushcn/processed/ushcn.pt
```

If using the benchmark's raw `small_chunked_sporadic.csv` instead, place it in `data/ushcn/raw/` under the same irregular-time-series directory. The original loader creates the processed file. Use the benchmark-specific data rather than a newly assembled NOAA dataset.

### 3. Human Activity

Obtain the processed Human Activity benchmark from [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN). Place the file in:

```text
experiments/scripts/irregular_time_series/data/activity/processed/data.pt
```

The original KRNO loader can also download and process the [UCI raw activity file](https://archive.ics.uci.edu/ml/machine-learning-databases/00196/ConfLongDemo_JSI.txt) when the processed file is absent. Prefer the provided processed benchmark when reproducing results.

### 4. MuJoCo

Download [`mujoco.npy`](https://github.com/yongkyung-oh/Stable-Neural-SDEs/blob/main/benchmark_forecasting/datasets/mujoco.npy) from the forecasting benchmark of [Stable Neural SDEs](https://github.com/yongkyung-oh/Stable-Neural-SDEs). Its upstream location is `benchmark_forecasting/datasets/mujoco.npy`.

Use the benchmark loader to construct the regular and 30%, 50%, and 70% missing-observation settings. These settings are derived from the same source dataset, not separate downloads. The archived KRNO repository imports a modified `datasets.mujoco.get_data_krno` loader that is not included in that archive; the upstream `get_data` implementation is not a verified drop-in replacement. For SHIFT, use the corresponding MuJoCo loader and configure the path to the downloaded file.

### 5. Crypto

Download `train.csv` and `asset_details.csv` from [G-Research Crypto Forecasting](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data). A Kaggle account and acceptance of the applicable competition terms may be required.

Place both CSV files in `experiments/dataset/Cryptos/`. From the KRNO repository root, run:

```bash
(cd experiments/dataset/Cryptos && python cryptos_data_gen.py)
```

The script creates `train.npy` and `test.npy`, shifts the target by 15 rows and retains the final 10,000 processed observations per asset as test data. Use the resulting files with the Crypto benchmark loader.

### 6. Player Trajectory

For reproduction, obtain the [preprocessed KNF trajectory dataset](https://drive.google.com/drive/folders/1N_wo1I7G62HgML5yL4FTEzbfekh4vZ?usp=sharing) referenced by the original KRNO README. Place `train.npy` and `test.npy` in `experiments/dataset/PlayerTraj/`.

The original tracking data are available at [NBA Player Movements](https://github.com/linouk23/NBA-Player-Movements/tree/master/data). The raw-data alternative uses `traj_data_gen.py` with extracted game JSON files in `json_data/`. The archived script unconditionally creates that directory, so change `os.mkdir('json_data')` to `os.makedirs('json_data', exist_ok=True)` if it already exists. Regenerating the dataset is not guaranteed to reproduce the released sample and split, even though the archived script contains a fixed NumPy seed.

### 7. M4

The M4 preparation script downloads the official training and testing CSV files from the [M4 competition repository](https://github.com/Mcompetitions/M4-methods). From the KRNO repository root (with Python, NumPy, pandas and `wget` installed), run:

```bash
(cd experiments/dataset/M4_KNF && python m4_data_gen.py)
```

The script generates `train.npy` and `test.npy` containing the six M4 frequency groups. SHIFT's reported experiments use the Quarterly, Weekly and Daily subsets.

### 8. Shallow Water

Download the [LOCA dataset archive](https://drive.google.com/file/d/1UyjKnsL15FUHESO4rUt3Hg_CkFlxoCPz/view?usp=sharing) linked in the [official LOCA repository](https://github.com/PredictiveIntelligenceLab/LOCA). Extract the shallow-water files `train_SW.npz` and `test_SW.npz` and place them in:

```text
experiments/scripts/shallow_water_krno/loca-data/
├── train_SW.npz
└── test_SW.npz
```

For benchmark comparison, retain the supplied train/test files and use the corresponding recursive rollout evaluation rather than substituting an independently generated simulation dataset.

### Reproducibility and data access

- Keep the original benchmark data partitions, preprocessing, missingness settings, forecast horizons and evaluation metrics when comparing models.
- Use the original dataset licenses and access procedures. In particular, restricted MIMIC-III files must not be committed to a public repository.
- For source-specific preparation details, see the [KRNO dataset README](https://github.com/srinathdama/ShiftingTime/blob/main/experiments/dataset/ReadMe.md), [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN), [Stable Neural SDEs](https://github.com/yongkyung-oh/Stable-Neural-SDEs), [KNF](https://github.com/google-research/google-research/tree/master/KNF), and [LOCA](https://github.com/PredictiveIntelligenceLab/LOCA).
