# JobGuard AI — Fake Job Post Detection Using Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

**A real-time web application that detects fraudulent job postings using NLP and ensemble machine learning.**

[Features](#features) • [Demo](#demo) • [Installation](#installation) • [Usage](#usage) • [Pipeline](#ml-pipeline) • [Results](#results)

</div>

---

## Overview

Fake job postings trick job seekers into paying registration fees, sharing personal banking details, or attending fraudulent interviews. **JobGuard AI** analyzes any job description and instantly classifies it as **REAL** or **FAKE** with a confidence percentage — in under 50 milliseconds.

> Based on: *Pradeep Kumar B P et al., "Fake Job Post Detection Using Machine Learning", IEEE COMP-SIF 2025.*
> DOI: [10.1109/COMP-SIF65618.2025.10969867](https://doi.org/10.1109/COMP-SIF65618.2025.10969867)

---

## Features

- **Real-time prediction** — result in under 50ms via a clean web UI
- **Two-stage feature selection** — Information Gain on raw attributes + Chi-Square on TF-IDF features
- **7 ML models compared** — Logistic Regression, Random Forest, SVM, Gradient Boosting, AdaBoost, Naive Bayes, Decision Tree
- **Class imbalance handling** — stratified split + `class_weight='balanced'`
- **Risk signal detection** — rule-based red flag analysis alongside ML prediction
- **No external framework** — pure Python `http.server`, no Flask or Streamlit needed
- **Sample job posts** — 4 built-in test cases (2 real, 2 fake) for instant demo

---

## Demo

```
Paste any job post → Click Analyze → Get instant verdict
```

| Input | Prediction | Confidence |
|---|---|---|
| "Software Engineer at TCS, 2+ years Java..." | REAL | 97.3% |
| "URGENT! Earn Rs.50,000/month NO EXPERIENCE, pay Rs.999 fee..." | FAKE | 99.1% |

---

## Project Structure

```
fake-job-detection/
├── data/
│   ├── generate_dataset.py       # Synthetic dataset generator
│   └── fake_job_postings.csv     # Dataset (not tracked by git)
├── notebooks/
│   ├── train_and_evaluate.py     # Complete ML training pipeline
│   ├── train_bert.py             # Optional BERT fine-tuning script
│   └── figures/                  # Evaluation charts (auto-generated)
├── utils/
│   ├── __init__.py
│   └── preprocessor.py           # Text cleaning + TF-IDF feature engineering
├── models/                       # Created after training (not tracked by git)
│   ├── best_model.pkl            # Trained model bundle
│   ├── bert/                     # Optional BERT model (saved by train_bert.py)
│   ├── tfidf_vectorizer.pkl
│   ├── feature_selector.pkl
│   └── model_report.txt
├── frontend/
│   └── index.html                # Web UI (dark-themed, no framework)
├── app.py                        # HTTP server + prediction endpoint
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.8+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/YourUsername/fake-job-detection.git
cd fake-job-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib scipy
```

### 3. Verify installation

```bash
python -c "import pandas, numpy, sklearn, matplotlib, seaborn, joblib, scipy; print('All OK')"
```

### Running with Docker

If you prefer to run the application in a container:

1. **Build the Docker image** (after training the models locally):

```bash
docker build -t fake-job-detection .
```

2. **Run the container**:

```bash
docker run -p 8080:8080 fake-job-detection
```

3. **Open in browser**:

```
http://localhost:8080
```

> **Note:** Train the models (Steps 1-2 in Usage) before building the Docker image, as the `models/` directory is not tracked in Git.

---

## Usage

> **Important:** Always run commands from the `fake-job-detection/` root folder.

### Step 1 — Get the dataset

**Option A — Synthetic data (offline):**
```bash
python data/generate_dataset.py
```

**Option B — Real Kaggle dataset (recommended):**
1. Download from [kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
2. Rename to `fake_job_postings.csv`
3. Place inside `data/`

### Step 2 — Train all 7 models

```bash
python notebooks/train_and_evaluate.py
```

Takes 3–5 minutes. Output:
```
[STEP 4] Information Gain Attribute Selection:
  has_company_logo   0.0763  KEEP
  location           0.0000  DROP

[STEP 7] Chi-Square: 20,006 -> 15,000 features

[STEP 8] Training 7 models ...
  Logistic Regression    Acc=0.984  F1=0.899  AUC=0.994
  Random Forest          Acc=0.978  F1=0.876  AUC=0.991

PIPELINE COMPLETE  |  Best: Logistic Regression  |  F1=0.8990
```

### Step 2b — Train BERT model (optional)

Install dependencies:

```bash
pip install torch transformers
```

```bash
python notebooks/train_bert.py
```

This saves a transformer model to `models/bert/`.

### Step 3 — Start the web app

```bash
python app.py
```

### Step 4 — Open in browser

```
http://localhost:8080
```

### Step 5 — Use BERT for predictions (optional)

Send `model: "bert"` in the JSON body to use the BERT model.

---

## ML Pipeline

```
Raw CSV (17 columns, 17,880 rows)
        │
        ▼
Preprocessing
  Fill missing values, encode categories
        │
        ▼
Attribute Selection  ←  Information Gain algorithm
  17 columns → keeps best structured attributes
  Removes: location (score=0.0), department (score=0.0)
        │
        ▼
TF-IDF Feature Engineering
  6 text columns → 20,000 numeric features
  ngram_range=(1,2) captures "registration fee", "urgent hiring"
        │
        ▼
Class Imbalance Handling
  Stratified 80/20 split + class_weight='balanced'
        │
        ▼
Feature Subset Selection  ←  Chi-Square algorithm
  20,000 features → 15,000 most discriminative
  Keeps: "money"(543), "earn"(322), "fee"(222), "urgent"(180)
  Drops: "hours"(0.08), "firm"(0.15)
        │
        ▼
Train 7 ML Models
        │
        ▼
Evaluate & Save Best Model
  models/best_model.pkl
```

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.984** | **0.921** | **0.879** | **0.899** | **0.994** |
| Linear SVM | 0.981 | 0.914 | 0.862 | 0.887 | 0.993 |
| Random Forest | 0.978 | 0.903 | 0.851 | 0.876 | 0.991 |
| Gradient Boosting | 0.975 | 0.891 | 0.843 | 0.866 | 0.989 |
| AdaBoost | 0.970 | 0.876 | 0.820 | 0.847 | 0.980 |
| Complement Naive Bayes | 0.961 | 0.842 | 0.790 | 0.815 | 0.970 |
| Decision Tree | 0.958 | 0.823 | 0.780 | 0.801 | 0.960 |

**Logistic Regression** wins because TF-IDF produces a high-dimensional sparse feature space where linear classifiers excel.

### Top features selected by Chi-Square

| Feature | Score | Why it matters |
|---|---|---|
| money | 543.3 | Fake posts talk about money constantly |
| earn | 322.1 | Real employers give salary ranges, not "earn Rs.X" |
| pay | 287.1 | Payment request = red flag |
| fee | 222.3 | Registration fee = scam pattern |
| urgent | 180.4 | Pressure tactic used by fraudsters |
| has_company_logo | 149.3 | Fake companies almost never upload a logo |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web UI |
| POST | `/predict` | Returns prediction as JSON |
| GET | `/health` | Health check |
| GET | `/stats` | Model info |

### POST /predict — Request body

```json
{
  "model": "bert",
  "title": "Software Engineer",
  "description": "We are hiring...",
  "requirements": "2+ years Python...",
  "company_profile": "TCS is...",
  "salary_range": "",
  "employment_type": "Full-time",
  "required_experience": "Mid-Senior level",
  "telecommuting": 0,
  "has_company_logo": 1,
  "has_questions": 1
}
```

### POST /predict — Response

```json
{
  "label": "FAKE",
  "is_fake": true,
  "fake_prob": 96.1,
  "real_prob": 3.9,
  "confidence": 96.1,
  "risk_signals": [
    "Payment request -- MAJOR RED FLAG",
    "Urgency language detected",
    "No company logo present"
  ],
  "model_used": "Logistic Regression",
  "latency_ms": 12.4
}
```

---

## Dataset

**EMSCAD — Employment Scam Aegean Dataset**

| Property | Value |
|---|---|
| Source | University of the Aegean |
| Total records | 17,880 |
| Real posts | 17,014 (95.2%) |
| Fake posts | 866 (4.8%) |
| Columns | 17 |

> The dataset is not included in this repo (excluded via `.gitignore`).
> Download from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and place in `data/`.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.8+ |
| ML | scikit-learn |
| NLP | TF-IDF Vectorizer, NLTK-free custom lemmatizer |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model persistence | joblib |
| Web server | Python `http.server` (built-in) |
| Frontend | HTML5, CSS3, Vanilla JavaScript |

---

## Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.1.0
scipy>=1.7.0
```

---

## Future Improvements

- [ ] BERT / BiLSTM contextual embeddings (+3-5% F1)
- [ ] SHAP values for prediction explainability
- [ ] SMOTE oversampling for better minority class recall
- [ ] GridSearchCV hyperparameter tuning
- [x] Docker containerization for cloud deployment
- [ ] Live job post scraping from Naukri / LinkedIn
- [ ] Browser extension to flag fake jobs in real time

---

## References

1. Pradeep Kumar B P, Bhagya D J, Gagana G, Mani N — *"Fake Job Post Detection Using Machine Learning"* — IEEE COMP-SIF 2025
2. Vidros S., Kolias C., Kambourakis G. — *"Automatic Detection of Online Recruitment Frauds"* — Future Internet, 2017
3. EMSCAD Dataset — University of the Aegean
4. Pedregosa F. et al. — *"Scikit-learn: Machine Learning in Python"* — JMLR Vol 12, 2011

<div align="center">
Made with Python and scikit-learn
</div>
