<div align="center">

# Crowdfunding Campaign Success Prediction Model

### Original Flask inference service for a L1 logistic-regression campaign model

This repository preserves the original model-serving component developed for a broader crowdfunding-readiness product at **LIFTWOMEN Group**.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Inference-000000?logo=flask&logoColor=white)
![Model](https://img.shields.io/badge/Model-L1%20Logistic%20Regression-0A7E8C)

</div>

---

## Evidence snapshot

| Component | Stored configuration |
|---|---|
| Classifier | Logistic regression |
| Regularisation | L1 penalty |
| Solver | `saga` |
| Maximum iterations | 5,000 |
| Input schema | 41 columns |
| Non-zero coefficients | 13 |
| Numerical preprocessor | `StandardScaler` |
| Training rows recorded by scaler | 136 |
| Serialization version | scikit-learn 1.6.1 |

L1 regularisation reduced 28 of the 41 coefficients to zero, leaving a smaller active feature set.

An audited notebook experiment associated with the model recorded approximately **88.57% accuracy**, **75.00% F1** and **88.46% ROC-AUC** on its held-out split. The source data and complete training/evaluation procedure are not included in this repository, so the result cannot be independently reproduced here.

## Current purpose

This is a historical model-serving case study, not the recommended public runtime.

The related [`crowdfunding-success-predictor`](https://github.com/Lukeyone/crowdfunding-success-predictor) repository provides the safer portfolio application by expressing the learned scaling values and logistic-regression coefficients directly in Python rather than loading serialized objects.

This repository remains useful for studying:

- training/inference schema alignment;
- fitted preprocessing artefacts;
- date-derived categorical features;
- Flask model serving;
- version-sensitive model serialization;
- the risks and limitations of publishing an inference snapshot without its training pipeline.

## Prediction inputs

Users provide:

- funding goal;
- whether the campaign includes a video;
- whether stretch goals are planned;
- planned start date;
- planned end date.

The service derives campaign duration, launch month and ending fortnight, aligns the row to the fixed 41-column schema, applies the fitted scaler and returns the positive-class probability.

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
Fitted StandardScaler
     ↓
L1 logistic-regression classifier
     ↓
Estimated probability of success
```

## Running locally

```bash
git clone https://github.com/Lukeyone/Prediction-App.git
cd Prediction-App
python -m venv .venv
```

Activate the environment and install the exact serializer-compatible dependency:

```bash
pip install Flask pandas numpy scikit-learn==1.6.1
python app.py
```

Open `http://127.0.0.1:5000`.

## Security note: pickle loading

Python pickle-compatible artefacts can execute code during deserialization. Load only files obtained from a trusted source and reviewed as part of the repository.

For a public demonstration, explicit model parameters or a safer portable format are preferable. This is why the related current portfolio application no longer loads these objects at runtime.

## Limitations

- The scaler records only 136 training observations.
- The original source dataset is absent.
- The full split, preprocessing and evaluation procedure cannot be reproduced here.
- Historical performance may not generalise across platforms, campaign categories or time periods.
- Probability calibration has not been demonstrated.
- No model-monitoring, drift, version-governance or rollback process is included.
- A production service would need stronger validation, automated tests, structured logging and error handling.

## Portfolio context

This repository demonstrates:

- translating a notebook-trained model into a web service;
- preserving feature consistency between training and inference;
- engineering date-derived and categorical features at request time;
- loading fitted preprocessing and classifier artefacts;
- recognising the evidence and security limits of serialized model snapshots.

## Author

**Lachlan McDonald**  
Applied AI & Machine Learning Engineer · Software Engineer

[Portfolio](https://lukeyone.github.io) · [LinkedIn](https://www.linkedin.com/in/lachlanmcdonaldtech) · [Email](mailto:lachlanmcdonald2000@gmail.com)
