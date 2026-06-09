# Titanic - Exploratory Data Analysis

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.x-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Overview

A thorough exploratory data analysis (EDA) on the classic Titanic dataset. This project uncovers survival patterns using statistical analysis and visualizations.

## Key Findings

- Women had a ~74% survival rate vs ~19% for men
- Passengers in 1st class had significantly higher survival odds
- Age and fare were strong predictors of survival

## Project Structure

```
ds-eda-titanic/
├── data/
│   └── titanic.csv          # Dataset (download from Kaggle)
├── notebooks/
│   └── eda_titanic.ipynb    # Main analysis notebook
├── outputs/
│   └── figures/             # Saved plots
├── src/
│   └── eda.py               # Reusable EDA utilities
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook notebooks/eda_titanic.ipynb
```

## Dataset

Download `titanic.csv` from [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic) and place it in the `data/` folder.

## Tech Stack

- Python 3.10
- Pandas, NumPy
- Matplotlib, Seaborn
- Jupyter Notebook
