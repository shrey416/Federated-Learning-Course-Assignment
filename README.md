# Federated Learning Credit Score Optimization

This repository splits the standard Federated Learning pipeline into 4 logically grouped Jupyter Notebooks for enhanced performance, analytics, and execution stability.

## Features
- **Notebook 1**: Deep exploratory cleaning and dataset preprocessing. Implements advanced feature engineering and saves state arrays directly into the `data/` volume.
- **Notebook 2**: Robust analytical visualizations. Charts out target comparisons, radar graphs, correlation heatmaps, outputted into the `results/` folder.
- **Notebook 3**: Implements foundational models (FedAvg, IID / Non-IID). All trained weights and convergence evaluations run faster and correctly on local infrastructure. 
- **Notebook 4**: Implements strict local differential privacy equations alongside simulated multiparty secure aggregation.

## How to use
Run the notebooks sequentially from 1 to 4 on your local computer using Python 3.13. All required packages to reproduce everything accurately are found inside.
