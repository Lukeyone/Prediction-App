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

The model was developed in Google Colab and exported as a scikit-learn classifier and preprocessing scaler. The Flask application reproduces the training-time feature schema, processes form input and returns a probability estimate through a lightweight web interface.

The broader product combined this probability with a structured readiness questionnaire covering campaign positioning, audience, launch planning, fulfilment and risk. A sanitised public demonstration of that combined workflow is available in the [Crowdfunding Success Predictor repository](https://github.com/Lukeyone/crowdfunding-success-predictor).

## Model snapshot

The serialized artefacts in this repository contain the following fitted pipeline components:

| Component | Stored configuration |
|---|---|
| Classifier | `LogisticRegression` |
| Regularisation | L1 penalty |
| Solver | `saga` |
| Maximum iterations | 5,000 |
| Input features | 41 |
| Non-zero learned coefficients | 13 |
| Numerical preprocessor | `StandardScaler` |
| Training rows recorded by scaler | 136 |
| scikit-learn version | 1.6.1 |

L1 regularisation reduced 28 of the 41 learned coefficients to zero, leaving a smaller set of active campaign and timing signals in the fitted model.

## Prediction inputs

Users provide five campaign-planning inputs:

| Input | Processing |
|---|---|
| Funding goal | Parsed as a numeric value and standardised |
| Campaign video | Encoded as a binary feature |
| Stretch goals | Encoded as a binary feature |
| Planned start date | Converted into an encoded start month |
| Planned end date | Used to calculate campaign length and an encoded ending fortnight |

The application calculates campaign length automatically from the two dates.

## Feature engineering

The model expects a fixed 41-column input schema:

- Funding goal
- Campaign length
- Video indicator
- Stretch-goal indicator
- 11 one-hot start-month columns
- 26 one-hot end-fortnight columns

At inference time, the application:

1. Parses and validates the submitted values.
2. Calculates the number of campaign days.
3. Extracts the launch month.
4. Converts the end date into a fortnight-of-year value.
5. One-hot encodes the two timing variables.
6. Adds any expected columns absent from the single input row.
7. Reorders all columns to match the fitted model schema.
8. Applies the stored scaler to funding goal and campaign length.
9. Calls `predict_proba` and displays the estimated success probability.

## Inference architecture

```text
Browser form
     ↓
Flask `/predict` route
     ↓
Input parsing and campaign-length calculation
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

## Model interpretation

Inspection of the stored model shows that its strongest active signals include:

- A lower probability estimate as funding goals increase, after standardisation
- A positive coefficient for campaigns containing a video
- A positive coefficient for campaign length within the observed dataset
- Several non-zero launch-month and ending-fortnight effects

These are associations learned from the historical training sample. They should not be interpreted as causal rules or universal crowdfunding advice.

## Project structure

```text
Prediction-App/
├── app.py                 # Flask routes, preprocessing and model inference
├── model.pkl              # Fitted logistic-regression classifier
├── scaler.pkl             # Fitted numerical StandardScaler
├── static/
│   ├── index.css          # Input-page styling
│   └── result.css         # Result-page styling
├── templates/
│   ├── index.html         # Campaign input form
│   └── result.html        # Probability result view
└── README.md
```

## Running locally

### 1. Clone the repository

```bash
git clone https://github.com/Lukeyone/Prediction-App.git
cd Prediction-App
```

Because this repository is private, the cloning account must have access.

### 2. Create and activate a virtual environment

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS or Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install Flask pandas numpy scikit-learn==1.6.1
```

The model and scaler were serialized with scikit-learn 1.6.1. Using the same version avoids compatibility warnings or changed deserialization behaviour.

### 4. Start the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in a browser.

## Responsible use and limitations

- The training sample was small: the stored scaler records 136 observations.
- The training notebook, source dataset and complete evaluation procedure are not included in this repository.
- Historical performance figures therefore cannot be independently reproduced from this snapshot alone.
- The model has not been demonstrated to be calibrated across different crowdfunding platforms, industries or time periods.
- The prediction is decision support, not a guarantee, financial recommendation or substitute for expert review.
- Serialized pickle files can execute code during loading. Only load artefacts from a trusted source.
- Flask debug mode is enabled for local development and should be disabled before deployment.
- A production version should add validation, automated tests, monitoring, model-version tracking and structured error handling.

## Portfolio context

This repository demonstrates the model-serving layer of the project:

- Translating a Colab-trained model into a web application
- Preserving training/inference feature consistency
- Engineering date-based and categorical features at request time
- Loading fitted preprocessing and classifier artefacts
- Returning interpretable probability output through Flask

The public [Crowdfunding Success Predictor](https://github.com/Lukeyone/crowdfunding-success-predictor) demonstrates the surrounding readiness-assessment workflow without distributing the original serialized artefacts.

## Author

**Lachlan McDonald**  
Applied AI Engineer · Software Engineer · Data Scientist

[LinkedIn](https://www.linkedin.com/in/lachlanmcdonaldtech) · [GitHub](https://github.com/Lukeyone)
