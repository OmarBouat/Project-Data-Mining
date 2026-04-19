# Data Mining Project - Crop Recommendation

## Project Description

This project recommends the most suitable crop based on agro-climatic and soil parameters. It provides a complete machine learning pipeline, from preprocessing and feature analysis to model optimization and evaluation.

## Table of Contents

1. [Project Structure](#project-structure)
2. [Dataset](#dataset)
3. [Analysis Workflow](#analysis-workflow)
4. [Models Used](#models-used)
5. [Installation](#installation)
6. [Execution](#execution)
7. [Web Prediction App](#web-prediction-app)

## Project Structure

```
project data mining/
├── Crop_recommendation.csv         # Input dataset
├── notebooks/                      # Jupyter notebooks
│   └── analysis.ipynb
├── src/                            # Reusable Python modules
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── models.py
│   └── visualization.py
├── figures/                        # Generated plots
├── results/                        # Saved models and reports
├── config.yaml                     # Project configuration
├── requirements.txt                # Python dependencies
├── INSTRUCTIONS.md                 # Detailed usage guide
└── README.md                       # This file
```

## Dataset

- Name: Crop Recommendation Dataset
- Instances: 2200
- Features: 7
- Target: `label` (22 crop classes)

### Input Features

1. `N` - Nitrogen content in soil
2. `P` - Phosphorus content in soil
3. `K` - Potassium content in soil
4. `temperature` - Average temperature
5. `humidity` - Relative humidity
6. `ph` - Soil pH level
7. `rainfall` - Average rainfall

## Analysis Workflow

- Exploratory data analysis and visualization
- Outlier detection with IQR
- Data preprocessing and scaling
- Feature selection and importance analysis
- Training and tuning multiple models with CV=4
- Evaluation with confusion matrices and multiclass metrics
- Export of results, trained models, and figures

## Models Used

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)
4. Gradient Boosting

## Installation

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

## Execution

```bash
jupyter notebook notebooks/analysis.ipynb
```

## Web Prediction App

A simple web page is included for crop prediction using the trained Random Forest model.

### Run the app

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000` in your browser, enter the 7 input features, and click **Predict Crop**.

The app uses these saved artifacts from `results/`:

- `Random_Forest_model.pkl`
- `standard_scaler.pkl`
- `label_encoder.pkl`

## Expected Outputs

- Confusion matrix for each model
- Classification reports
- ROC curves and AUC scores
- Model comparison table
- Saved artifacts in `results/` and plots in `figures/`

## Context

Data mining course project for crop recommendation modeling and evaluation.
