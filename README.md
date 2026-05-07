# <img src="figures/logo.png" alt="LeapTS logo" width="25" /> LeapTS: Rethinking Time Series Forecasting as Adaptive Multi-Horizon Scheduling

This repository provides the code, datasets, and scripts to
reproduce the LeapTS experiments.


## 📦 Overview

This repository includes:

- 🔧 Ready-to-run experiment launchers
- 📊 Dataset files with source links
- 🧠 LeapTS model implementation
- 📝 Reproduction commands and output notes

**Framework Overview of LeapTS.**

![LeapTS Framework](figures/framework.png)


## ⚙️ Environment Setup

Create or update the conda environment:

```bash
bash set_env.sh
conda activate leap_ts
```

If you want the environment activation to stay in the current shell immediately,
use:

```bash
cd leap_ts
source set_env.sh
```

The setup script creates a conda environment named `leap_ts` with Python 3.9 and
installs dependencies from `requirements.txt`.


## 📁 Dataset Preparation

🔹 **Benchmark Datasets**

We support the following public datasets:

```text
Weather, Electricity, ILI, ETTh1, ETTh2, ETTm1, ETTm2, Exchange,
PEMS04, PEMS07, COVID-19, SP500, Wiki
```

📥 Download benchmark datasets from:

- [Google Drive](https://drive.google.com/file/d/1e8ZLA_RPpGqdjitfQ1bjXN-xWaCD3wwd/view?usp=sharing)

Then place the preprocessed files under the `./dataset/` directory:

```text
leap_ts/
  dataset/
    ETTh1.csv
    ETTh2.csv
    ETTm1.csv
    ETTm2.csv
    weather.csv
    electricity.csv
    exchange_rate.csv
    national_illness.csv
    PEMS04.npz
    PEMS07.npz
    covid.csv
    SP500.csv
    wiki_mini.csv
```

The CSV datasets must contain a `date` column. The PEMS datasets use `.npz`
files with a `data` key.


## 🚀 Running LeapTS

To train and evaluate LeapTS on a given dataset:

```bash
conda activate leap_ts
bash ./scripts/run_etth1.sh
```

Replace `run_etth1.sh` with one of the dataset scripts listed above.

Monitor the launcher log:

```bash
tail -f logs/etth1.launcher.log
```

------

## 📈 Outputs

Training and evaluation logs are written to `./logs/`. Runtime summaries are
written to `./results/`.

The final test metrics appear in each training log in the following format:

```text
>>>>>>>testing : <dataset>_<seq_len>_<pred_len>_LeapTS<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
mse:<value>, mae:<value>, rse:<value>
```
