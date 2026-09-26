# InVoLT: Innovation-Conditioned Low-Rank Volterra Learning for Long-Horizon Multivariate Energy Forecasting

This repository contains the anonymous implementation of InVoLT for multivariate energy forecasting.

## Requirements

Install the required packages with:

```bash
!pip install -r requirements.txt
```

## Data Preparation

Place the forecasting datasets under the `data/` directory following the standard TSLib directory structure.

For example:

```text
data/
└── alice_small.csv
```

Dataset paths can be specified using `--root_path` and `--data_path`.

## Running Experiments

Scripts for the evaluated datasets and forecasting horizons are provided in the `scripts/` directory.

Experiment configurations can be modified through the command-line arguments defined in `run.py`.