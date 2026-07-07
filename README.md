<div align="center">

# Crowdfunding Campaign Success Prediction Model

### The original machine-learning inference service behind a crowdfunding-readiness application

A Flask application that converts planned campaign details into a model-estimated probability of crowdfunding success.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Inference-000000?logo=flask&logoColor=white)
![Model](https://img.shields.io/badge/Model-Logistic%20Regression-0A7E8C)

</div>

---

## Overview

This repository preserves the original prediction component developed for a broader crowdfunding-readiness product at **LIFTWOMEN Group**.

The model was trained in Google Colab and exported as a scikit-learn classifier and preprocessing scaler. The Flask application recreates the training-time feature schema, validates form input and returns an estimated success probability through a lightweight web interface.

A sanitised demonstration of the broader workflow is available in the [Crowdfunding Success Predictor](https://github.com/Lukeyone/crowdfunding-success-predictor) repository.

## Model snapshot

| Component | Stored configuration |
|---|---|
| Classifier | Logistic regression |
| Regularisation | L1 penalty |
| Solver | `saga` |
| Maximum iterations | 5,000 |
| Input features | 41 |
| Non-zero coefficients | 13 |
| Numerical preprocessor | `StandardScaler` |
| Training rows recorded by scaler | 136 |
| scikit-learn version | 1.6.1 |

L1 regularisation reduced 28 of the 41 learned coefficients to zero, leaving a smaller set of active campaign and timing signals.

## Prediction inputs

Users provide five campaign-planning inputs:

- Funding goal
- Whether the campaign includes a video
- Whether stretch goals are planned
- Planned start date
- Planned end date

The application derives campaign length, launch month and ending fortnight before aligning the request to the fixed 41-column model schema.

## Inference architecture

```text
Browser form
     ↓
Flask /predict route
     ↓
Input validation and campaign-length calculation
     ↓
Date-derived feature engineering
     ↓
41-column schema alignment
     ↓
StandardScaler transformation
     ↓
L1 logistic-regression classifier
     ↓
Estimated probability of campaign success
```

## Running locally

```bash
git clone https://github.com/Lukeyone/Prediction-App.git
cd Prediction-App
python -m venv .venv
```

Activate the virtual environment, then install the dependencies:

```bash
pip install Flask pandas numpy scikit-learn==1.6.1
python app.py
```

Open `http://127.0.0.1:5000`.

The model artefacts were serialised with scikit-learn 1.6.1, so using the same version avoids compatibility warnings or changed deserialisation behaviour.

## Responsible use and limitations

- The stored scaler records only 136 training observations.
- The original source dataset and complete evaluation procedure are not included in this snapshot.
- Historical performance cannot be independently reproduced from this repository alone.
- The model has not been shown to be calibrated across platforms, industries or time periods.
- The output is decision support, not a guarantee or financial recommendation.
- Pickle files can execute code during loading; only load artefacts from trusted sources.
- A production service would need stronger validation, testing, monitoring, model versioning and error handling.

## Portfolio context

This repository demonstrates:

- Translating a notebook-trained model into a web application
- Preserving feature consistency between training and inference
- Engineering date-derived and categorical features at request time
- Loading fitted preprocessing and classifier artefacts
- Returning interpretable probability output through Flask

## Author

**Lachlan McDonald**  
Applied AI Engineer · Software Engineer · Data Scientist

[Portfolio](https://lukeyone.github.io) · [LinkedIn](https://www.linkedin.com/in/lachlanmcdonaldtech) · [GitHub](https://github.com/Lukeyone)
