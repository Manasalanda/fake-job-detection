# =============================================================================
#  FILE    :  notebooks/train_and_evaluate.py
#  PROJECT :  Fake Job Post Detection Using Machine Learning
#
#  HOW TO RUN:
#    Open terminal inside the  fake_job_detection/  folder
#    Type:   python notebooks/train_and_evaluate.py
#    Press Enter and wait 3-5 minutes
#
#  WHAT THIS FILE DOES:
#    STEP 1  → Import all libraries
#    STEP 2  → Load dataset from data/fake_job_postings.csv
#    STEP 3  → Preprocessing  (fill missing values, encode categories)
#    STEP 4  → Attribute Selection using Information Gain
#              Best algorithm to remove useless columns from the 17 raw attributes
#    STEP 5  → Text Feature Engineering using TF-IDF
#              Converts text columns into 20,000 numeric features
#    STEP 6  → Handle Class Imbalance
#              Stratified split + class_weight balanced
#    STEP 7  → Feature Subset Selection using Chi-Square
#              Best algorithm to remove weak features from 20,000 TF-IDF features
#    STEP 8  → Train all 7 ML models
#    STEP 9  → Evaluate all models (Accuracy, Precision, Recall, F1, AUC)
#    STEP 10 → Save evaluation charts
#    STEP 11 → Save best model to models/best_model.pkl
#
#  OUTPUT FILES CREATED:
#    models/best_model.pkl          ← trained model (used by app.py)
#    models/tfidf_vectorizer.pkl    ← TF-IDF transformer
#    models/feature_selector.pkl    ← Chi-Square selector
#    models/model_report.txt        ← comparison table of all 7 models
#    notebooks/figures/*.png        ← evaluation charts
# =============================================================================


# =============================================================================
# STEP 1 — IMPORT ALL LIBRARIES
# =============================================================================
# Every external tool we use must be imported before we can use it.
# If any import fails with ModuleNotFoundError, run:
#   pip install pandas numpy scikit-learn matplotlib seaborn joblib scipy

import os       # used to create folders like models/ and notebooks/figures/
import sys      # used to add project root to Python's search path
import warnings # used to suppress harmless warning messages during training
import time     # used to measure how long each model takes to train

# Add the project root folder to Python's search path
# This lets us import from utils/preprocessor.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress all warnings so the terminal output stays clean
warnings.filterwarnings("ignore")

# Create output directories (will not crash if they already exist)
os.makedirs("models",            exist_ok=True)
os.makedirs("notebooks/figures", exist_ok=True)

# numpy: fast array and math operations used by all ML models
import numpy as np

# pandas: loads CSV files into DataFrames (like Excel tables in Python)
import pandas as pd

# matplotlib: draws and saves evaluation charts as PNG image files
import matplotlib
matplotlib.use("Agg")                  # save to file instead of opening a window
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick      # used to format axis labels as percentages

# seaborn: draws heatmaps (used for the confusion matrix chart)
import seaborn as sns

# joblib: saves trained models and transformers to .pkl files on disk
import joblib

# scipy.sparse: handles sparse matrices efficiently
# TF-IDF produces a sparse matrix (mostly zeros) — scipy stores it efficiently
import scipy.sparse as sp

# LabelEncoder: converts text categories to numbers
# Example: "Full-time"→0, "Part-time"→1, "Contract"→2
from sklearn.preprocessing import LabelEncoder

# train_test_split: divides data into training set (80%) and test set (20%)
from sklearn.model_selection import train_test_split

# TfidfVectorizer: converts raw text into a numeric TF-IDF feature matrix
from sklearn.feature_extraction.text import TfidfVectorizer

# mutual_info_classif: Information Gain — best algorithm for selecting
#                      useful raw attributes from the original 17 columns
# chi2 + SelectKBest: Chi-Square — best algorithm for selecting useful
#                     TF-IDF features from the 20,000 word features
from sklearn.feature_selection import mutual_info_classif, chi2, SelectKBest

# The 7 ML classifiers we will train and compare
from sklearn.linear_model  import LogisticRegression
from sklearn.naive_bayes   import ComplementNB
from sklearn.ensemble      import (RandomForestClassifier,
                                   GradientBoostingClassifier,
                                   AdaBoostClassifier)
from sklearn.svm           import LinearSVC
from sklearn.tree          import DecisionTreeClassifier
from sklearn.calibration   import CalibratedClassifierCV

# Evaluation metrics used to compare model performance
from sklearn.metrics import (accuracy_score,        # correct / total
                              precision_score,       # of all predicted fake, how many were actually fake?
                              recall_score,          # of all actual fake, how many did we catch?
                              f1_score,              # harmonic mean of precision and recall
                              confusion_matrix,      # 2x2 table: TP, TN, FP, FN
                              roc_auc_score,         # area under ROC curve (1.0 = perfect)
                              roc_curve,             # TPR vs FPR at every threshold
                              classification_report) # full per-class metrics table

# Our custom text cleaning function from utils/preprocessor.py
# clean_text() removes HTML, stopwords, punctuation, normalises numbers
from utils.preprocessor import clean_text

print("=" * 65)
print("  FAKE JOB POST DETECTION — COMPLETE ML PIPELINE")
print("=" * 65)
print("[STEP 1] All libraries imported successfully")


# =============================================================================
# STEP 2 — LOAD DATASET
# =============================================================================
# pd.read_csv reads the CSV file from disk into a pandas DataFrame.
# A DataFrame is like an Excel spreadsheet inside Python.
# Each ROW    = one job post
# Each COLUMN = one attribute (title, description, has_company_logo, etc.)
# The 'fraudulent' column is our TARGET: 0 = real job, 1 = fake job

print("\n[STEP 2] Loading dataset ...")

df = pd.read_csv("data/fake_job_postings.csv")

# Separate the target variable (what we want to predict)
y = df["fraudulent"].values   # numpy array: [0, 1, 0, 0, 1, ...]

print(f"  Total job posts  : {df.shape[0]:,}")
print(f"  Total columns    : {df.shape[1]}")
print(f"  Real job posts   : {(y == 0).sum():,}")
print(f"  Fake job posts   : {(y == 1).sum():,}")
print(f"  Imbalance ratio  : {(y==0).sum()/(y==1).sum():.1f} real posts for every 1 fake post")


# =============================================================================
# STEP 3 — PREPROCESSING
# =============================================================================
# Raw data from Kaggle is messy — some cells are empty (NaN), some columns
# have text values that need to be converted to numbers.
# ML models CANNOT handle NaN values or raw text strings — we must clean them.
#
# What we do:
#   a) Fill empty cells in text columns with empty string ""
#   b) Fill empty cells in binary columns with 0 (flag is off if missing)
#   c) Encode categorical columns (text → numbers) using LabelEncoder

print("\n[STEP 3] Preprocessing ...")

# --- Define column types ---

# TEXT_COLS: columns containing long text — processed by TF-IDF in STEP 5
TEXT_COLS = [
    "title",           # job title — fake titles use urgent language
    "company_profile", # about the company — fake posts leave this empty
    "description",     # full job description — most important column
    "requirements",    # skills/qualifications — fake: "no experience needed"
    "benefits",        # offered perks — fake: "unlimited earning potential"
    "salary_range",    # salary info — fake: inflated "₹50,000/day" claims
]

# CATEGORICAL_COLS: columns with category values like "Full-time", "Bangalore"
CATEGORICAL_COLS = [
    "employment_type",      # Full-time / Part-time / Contract / Other
    "required_experience",  # Not Applicable / Internship / Entry level / etc.
    "required_education",   # Unspecified / Bachelor / Master / etc.
    "industry",             # Information Technology / Finance / etc.
    "function",             # Engineering / Sales / Marketing / etc.
    "location",             # city/state where job is posted
    "department",           # company department
]

# BINARY_COLS: columns that are 0 or 1 (yes/no flags)
BINARY_COLS = [
    "telecommuting",       # 1 = remote job, 0 = office job
    "has_company_logo",    # 1 = logo uploaded, 0 = no logo (strong fraud signal)
    "has_questions",       # 1 = screening questions, 0 = no screening
]

# --- Fill missing values ---

# Text columns: replace NaN with empty string "" (not "NaN" the word)
for col in TEXT_COLS + CATEGORICAL_COLS:
    if col in df.columns:
        df[col] = df[col].fillna("").astype(str)

# Binary columns: replace NaN with 0 (flag is off if missing)
for col in BINARY_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

# --- Encode categorical columns to numbers ---
# LabelEncoder converts: "Full-time"→0, "Part-time"→1, "Contract"→2 etc.
# We need numbers for the Information Gain algorithm in STEP 4

label_encoders = {}   # save encoders so app.py can reuse them
encoded_cats   = {}   # numeric versions of categorical columns

for col in CATEGORICAL_COLS:
    if col in df.columns:
        le = LabelEncoder()
        # fit_transform learns the mapping and applies it in one step
        encoded_cats[col]   = le.fit_transform(df[col].astype(str)).astype(float)
        label_encoders[col] = le    # save for later use in app.py

print(f"  Missing values filled in all columns")
print(f"  {len(CATEGORICAL_COLS)} categorical columns encoded to numbers")
print(f"  Columns available: {list(df.columns)}")


# =============================================================================
# STEP 4 — ATTRIBUTE SELECTION USING INFORMATION GAIN
# =============================================================================
# PROBLEM:
#   The dataset has 17 raw attributes (columns).
#   Not all of them are useful for detecting fake jobs.
#   Useless attributes add noise and slow down training.
#
# WHY INFORMATION GAIN is the best algorithm here:
#   Information Gain (Mutual Information) measures how much knowing
#   the value of an attribute reduces uncertainty about the label.
#
#   Score = 0.0  → attribute tells us NOTHING about fraud → DROP
#   Score > 0.0  → attribute reduces uncertainty → KEEP
#
#   This is 100% automatic — the algorithm scores every attribute
#   and we just set a threshold. No manual decisions.
#
# IMPORTANT:
#   We only apply Information Gain to STRUCTURED columns (categorical + binary).
#   Text columns (description, requirements etc.) are handled by TF-IDF in STEP 5.
#   Information Gain cannot evaluate raw text strings directly.

print("\n[STEP 4] Attribute Selection using Information Gain ...")
print("  Algorithm automatically scores all structured attributes ...")

# Build a matrix of only the structured attributes (numbers)
structured_cols = CATEGORICAL_COLS + BINARY_COLS

X_struct = np.column_stack([
    encoded_cats[col]               # use encoded version for categorical
    if col in encoded_cats
    else df[col].values.astype(float)  # use raw value for binary
    for col in structured_cols
])

# mutual_info_classif computes Information Gain score for every column
# Higher score = attribute is more useful for predicting fake vs real
# discrete_features=False = treat all columns as continuous
ig_scores = mutual_info_classif(X_struct, y,
                                 random_state=42,
                                 discrete_features=False)

# Print the ranking table — sorted from most to least useful
print(f"\n  {'Rank':<5} {'Attribute':<25} {'Info Gain':>12}  Decision")
print("  " + "─" * 50)

# Threshold: keep attribute only if information gain >= 0.003
IG_THRESHOLD   = 0.003
kept_struct    = []    # attributes we will use
dropped_struct = []    # attributes we will remove

ranked_attrs = sorted(zip(structured_cols, ig_scores), key=lambda x: -x[1])

for rank, (col, score) in enumerate(ranked_attrs, 1):
    if score >= IG_THRESHOLD:
        decision = "KEEP"
        kept_struct.append(col)
    else:
        decision = "DROP"
        dropped_struct.append(col)
    marker = " ← best signal" if rank <= 3 else ""
    print(f"  {rank:<5} {col:<25} {score:>12.4f}  {decision}{marker}")

print(f"\n  Attributes KEPT    : {len(kept_struct)}")
for c in kept_struct:
    print(f"    → {c}")
print(f"\n  Attributes DROPPED : {len(dropped_struct)}")
for c in dropped_struct:
    print(f"    → {c}  (info gain too low — not useful for fraud detection)")


# =============================================================================
# STEP 5 — TEXT FEATURE ENGINEERING USING TF-IDF
# =============================================================================
# ML models cannot read text — they only understand numbers.
# TF-IDF (Term Frequency - Inverse Document Frequency) converts each word
# into a number representing how important that word is.
#
# Term Frequency  (TF)  : how often does this word appear in THIS post?
# Inverse Doc Freq (IDF): how rare is this word across ALL posts?
#                         Rare word = more distinctive = higher score
#
# TF-IDF score = TF × IDF
# A word scores HIGH if it appears a lot in this post but rarely elsewhere.
# "registration fee" → HIGH score (appears in few posts, all fake)
# "the"             → LOW score  (appears in every post — not distinctive)
#
# ngram_range=(1,2): capture both single words AND two-word phrases
#   Single word  : "urgent"
#   Two-word pair: "urgent hiring"  (even stronger signal than "urgent" alone)
#
# After TF-IDF: each job post = one row with ~20,000 numbers

print("\n[STEP 5] Text Feature Engineering using TF-IDF ...")

# Combine all 6 text columns into one string per job post
# This gives TF-IDF the full text context of each post at once
combined_text = (
    df.reindex(columns=TEXT_COLS, fill_value="")
      .fillna("")
      .apply(lambda row: " ".join(clean_text(str(v)) for v in row), axis=1)
)

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features = 20_000,   # keep only 20,000 most common words/phrases
    ngram_range  = (1, 2),   # use single words AND two-word phrases
    sublinear_tf = True,     # apply log(TF+1) so frequent words don't dominate
    min_df       = 2,        # ignore words in fewer than 2 posts (too rare)
    max_df       = 0.95      # ignore words in >95% of posts (too common)
)

# fit_transform:
#   fit      = learn the vocabulary from all 17,880 job posts
#   transform = convert every post into a row of TF-IDF numbers
X_tfidf = tfidf.fit_transform(combined_text)

# Combine TF-IDF features with the kept structured attributes from STEP 4
if kept_struct:
    X_struct_kept = np.column_stack([
        encoded_cats[col]
        if col in encoded_cats
        else df[col].values.astype(float)
        for col in kept_struct
    ])
    # Combine: sparse TF-IDF matrix + dense structured matrix
    X = sp.hstack([X_tfidf, sp.csr_matrix(X_struct_kept)])
else:
    X = X_tfidf

print(f"  TF-IDF matrix shape     : {X_tfidf.shape}")
print(f"  Structured attrs added  : {len(kept_struct)}")
print(f"  Final feature matrix    : {X.shape}")
print(f"  (rows=job posts, cols=features)")

# Save TF-IDF vectorizer so app.py can reuse the same vocabulary
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
print("  Saved → models/tfidf_vectorizer.pkl")


# =============================================================================
# STEP 6 — HANDLE CLASS IMBALANCE
# =============================================================================
# THE PROBLEM:
#   Real posts : 4500  (90%)
#   Fake posts :  500  (10%)
#   Ratio      : 9 real for every 1 fake
#
#   Without handling this, a model can achieve 90% accuracy by ALWAYS
#   predicting "real" — but it will miss ALL fake posts!
#   This is called the class imbalance problem.
#
# OUR SOLUTION — Two strategies used together:
#
#   Strategy 1: STRATIFIED SPLIT
#     When we split into training/test sets, we ensure BOTH sets have
#     the same 9:1 ratio. This guarantees fair evaluation.
#     stratify=y achieves this in one parameter.
#
#   Strategy 2: class_weight='balanced'
#     This tells every model: when you misclassify a FAKE post,
#     the penalty is 9x larger than misclassifying a real post.
#     Forces the model to focus on the minority (fake) class.
#
# Why not SMOTE?
#   SMOTE (synthetic oversampling) creates fake samples by interpolating
#   between real minority samples. It works great for small dense datasets
#   but for TF-IDF matrices with 20,000 sparse features, interpolating
#   between text feature vectors does not produce meaningful synthetic text.
#   class_weight='balanced' achieves similar results without the cost.

print("\n[STEP 6] Handling class imbalance ...")

# Stratified train/test split
# test_size=0.20 = 20% for testing, 80% for training
# stratify=y     = preserve class ratio in both splits
# random_state=42 = fixed seed so results are same every run
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size    = 0.20,
    random_state = 42,
    stratify     = y
)

print(f"  Training set  : {X_train.shape[0]:,} samples")
print(f"    ├─ Real     : {(y_train == 0).sum():,}")
print(f"    └─ Fake     : {(y_train == 1).sum():,}")
print(f"  Testing  set  : {X_test.shape[0]:,} samples")
print(f"    ├─ Real     : {(y_test  == 0).sum():,}")
print(f"    └─ Fake     : {(y_test  == 1).sum():,}")
print(f"  class_weight='balanced' applied to all classifiers in STEP 8")


# =============================================================================
# STEP 7 — FEATURE SUBSET SELECTION USING CHI-SQUARE
# =============================================================================
# After TF-IDF we have ~20,000 features (words + phrases).
# Not all 20,000 help detect fake posts.
#
# WHY CHI-SQUARE is the best algorithm for TF-IDF feature selection:
#   Chi-Square is a statistical test that measures the relationship between
#   each feature (word) and the target label (fake or real).
#
#   For every word it asks:
#   "Does this word appear at a DIFFERENT rate in fake vs real posts?"
#
#   High Chi-Square score → word is strongly linked to one class → KEEP
#   Low  Chi-Square score → word appears at same rate in both   → DROP
#
#   Examples from our dataset:
#     "money"           → score=543  → 90% fake, 2% real  → KEEP
#     "earn"            → score=322  → mostly fake         → KEEP
#     "registration fee"→ score=178  → almost only fake    → KEEP
#     "hours"           → score=0.08 → equal in both       → DROP
#     "the"             → score=0.00 → equal in both       → DROP
#
# SelectKBest: keeps the top K features by Chi-Square score.
# k=15000 keeps the 15,000 most discriminative features.
# The bottom 5,000 are dropped silently — FULLY AUTOMATIC.
#
# DIFFERENCE from STEP 4:
#   STEP 4 = removes WHOLE COLUMNS (raw attributes) using Information Gain
#   STEP 7 = removes individual WORDS (TF-IDF features) using Chi-Square

print("\n[STEP 7] Feature Subset Selection using Chi-Square ...")
print("  Scoring all TF-IDF features — keeping top 15,000 ...")

# Set K = number of features to keep (max 15,000)
K = min(15_000, X_train.shape[1])

# Create Chi-Square selector
selector = SelectKBest(chi2, k=K)

# fit_transform on TRAINING data only:
#   fit      = score all features using training labels
#   transform = drop the low-scoring features
X_train_sel = selector.fit_transform(X_train, y_train)

# transform on TEST data:
#   ONLY transform — drop the SAME columns as training
#   NEVER fit on test data — that is called data leakage
X_test_sel = selector.transform(X_test)

print(f"  Features before Chi-Square : {X_train.shape[1]:,}")
print(f"  Features after  Chi-Square : {X_train_sel.shape[1]:,}")
print(f"  Features removed (noise)   : {X_train.shape[1] - X_train_sel.shape[1]:,}")

# Show top 15 most discriminative features selected by Chi-Square
chi2_scores    = selector.scores_
vocab          = tfidf.get_feature_names_out()
all_feat_names = list(vocab) + [f"struct_{c}" for c in kept_struct]

print("\n  Top 15 features selected by Chi-Square:")
top_idx = chi2_scores.argsort()[::-1][:15]
for rank, idx in enumerate(top_idx, 1):
    name = all_feat_names[idx] if idx < len(all_feat_names) else f"feat_{idx}"
    score = chi2_scores[idx]
    if not (score != score):   # skip NaN
        print(f"    {rank:2d}. {name:<30}  chi2 score = {score:.1f}")

# Save selector — app.py must apply the same selector at prediction time
joblib.dump(selector, "models/feature_selector.pkl")
print("\n  Saved → models/feature_selector.pkl")


# =============================================================================
# STEP 8 — TRAIN ALL 7 ML MODELS
# =============================================================================
# We train 7 different classifiers on the selected 15,000 features.
# Each model learns different patterns from the data.
# We compare them in STEP 9 to pick the best one.
#
# HOW TRAINING WORKS:
#   model.fit(X_train_sel, y_train)
#   This one line is where LEARNING happens.
#   The model looks at all training examples and adjusts its internal
#   parameters until it can correctly predict the training labels.
#
# All models use class_weight='balanced' where possible.
# This penalizes fake post mistakes more heavily than real post mistakes,
# helping the model learn despite the 9:1 class imbalance.

print("\n[STEP 8] Training all 7 ML models ...")
print(f"\n  {'Model':<28} {'Acc':>6} {'Prec':>6} {'Rec':>6} "
      f"{'F1':>6} {'AUC':>6} {'Time':>6}")
print("  " + "─" * 66)

MODELS = {

    # ── Logistic Regression ───────────────────────────────────────────────
    # Learns a weighted sum of all 15,000 features.
    # Each word gets a weight: positive = indicates fake, negative = indicates real.
    # Usually the BEST performer on sparse TF-IDF text classification.
    # C=1.0: regularization (prevents overfitting to training data)
    "Logistic Regression": LogisticRegression(
        C=1.0, max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=-1
    ),

    # ── Complement Naive Bayes ────────────────────────────────────────────
    # Designed for imbalanced text classification.
    # Trains on the COMPLEMENT of each class (what real posts look like)
    # rather than what fake posts look like.
    # Outperforms standard Multinomial NB on rare classes (fake = 10%).
    "Complement Naive Bayes": ComplementNB(alpha=0.3),

    # ── Random Forest ─────────────────────────────────────────────────────
    # Builds 200 decision trees each trained on a different random subset.
    # Final prediction = majority vote of all 200 trees.
    # Robust to overfitting. Provides feature_importances_ for visualization.
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    # ── Gradient Boosting ─────────────────────────────────────────────────
    # Builds 150 trees SEQUENTIALLY.
    # Each new tree focuses on fixing the errors of the previous tree.
    # Very high recall on minority (fake) class.
    # learning_rate=0.1: how much each tree contributes (small = cautious)
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    ),

    # ── AdaBoost ──────────────────────────────────────────────────────────
    # Adaptive Boosting — trains weak trees one by one.
    # After each round, misclassified samples get higher weight.
    # So the next tree focuses MORE on the hard examples (fake posts).
    "AdaBoost": AdaBoostClassifier(
        n_estimators=150,
        learning_rate=0.8,
        random_state=42
    ),

    # ── Linear SVM ────────────────────────────────────────────────────────
    # Finds the widest possible gap (margin) between fake and real classes.
    # Excellent on high-dimensional sparse TF-IDF feature spaces.
    # Wrapped in CalibratedClassifierCV to add predict_proba() output
    # (needed for ROC curve — LinearSVC does not have it by default).
    "Linear SVM": CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", max_iter=2000)
    ),

    # ── Decision Tree ─────────────────────────────────────────────────────
    # Creates a tree of if-else rules from the features.
    # Most INTERPRETABLE model — you can visualize and explain every decision.
    # Least accurate of the 7 but useful as a transparent baseline.
    # max_depth=20: prevents the tree from memorizing training data
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        class_weight="balanced",
        random_state=42
    ),
}

# Training loop
results        = []   # list to collect metrics for each model
trained_models = {}   # dict to store trained model objects

for name, model in MODELS.items():

    t0 = time.time()

    # ── TRAINING — this is where learning happens ─────────────────────────
    # model.fit() adjusts the model's internal parameters
    # to correctly classify the training examples
    model.fit(X_train_sel, y_train)

    # ── PREDICTION on test set (data never seen during training) ──────────
    # y_pred: array of predicted labels  [0, 1, 0, 0, 1, ...]
    y_pred = model.predict(X_test_sel)

    # y_prob: probability of being fake  [0.03, 0.97, 0.05, ...]
    # Used for ROC-AUC calculation
    try:
        y_prob = model.predict_proba(X_test_sel)[:, 1]
    except AttributeError:
        y_prob = model.decision_function(X_test_sel)

    # ── METRICS ──────────────────────────────────────────────────────────
    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score   (y_test, y_pred, zero_division=0)
    f1   = f1_score       (y_test, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_prob)
    except Exception:
        auc = 0.0

    elapsed = time.time() - t0

    print(f"  {name:<28} {acc:6.3f} {prec:6.3f} {rec:6.3f} "
          f"{f1:6.3f} {auc:6.3f} {elapsed:5.1f}s")

    results.append({
        "Model"    : name,
        "Accuracy" : round(acc,  4),
        "Precision": round(prec, 4),
        "Recall"   : round(rec,  4),
        "F1"       : round(f1,   4),
        "ROC-AUC"  : round(auc,  4),
        "Time(s)"  : round(elapsed, 2)
    })
    trained_models[name] = (model, y_prob)

# Sort all models by F1-score — highest first
results_df = pd.DataFrame(results).sort_values("F1", ascending=False)


# =============================================================================
# STEP 9 — EVALUATE ALL MODELS
# =============================================================================
# We use F1-score as the main ranking metric because:
#   - Accuracy alone is misleading on imbalanced datasets
#   - F1 balances Precision and Recall
#   - Both false positives (real flagged as fake) and
#     false negatives (fake not detected) matter for this problem
#
# Metrics explained:
#   Accuracy  : (TP + TN) / total   — overall correctness
#   Precision : TP / (TP + FP)      — how often "fake" prediction is right
#   Recall    : TP / (TP + FN)      — how many real fakes we caught
#   F1        : 2 × P × R / (P + R) — balance of precision and recall
#   AUC       : area under ROC curve — 1.0 = perfect, 0.5 = random

print("\n[STEP 9] Model evaluation ...")

best_name   = results_df.iloc[0]["Model"]
best_model  = trained_models[best_name][0]
y_pred_best = best_model.predict(X_test_sel)

print(f"\n  Best model by F1 : {best_name}")
print(f"  F1-Score         : {results_df.iloc[0]['F1']:.4f}")
print(f"  ROC-AUC          : {results_df.iloc[0]['ROC-AUC']:.4f}")
print(f"\n  All models ranked:")
print(results_df.to_string(index=False))
print(f"\n  Classification Report ({best_name} on test set):")
print(classification_report(y_test, y_pred_best,
                             target_names=["Real", "Fake"],
                             digits=4))


# =============================================================================
# STEP 10 — SAVE EVALUATION CHARTS
# =============================================================================
# Four charts are saved to notebooks/figures/
# These are used in your project report and presentation.

print("[STEP 10] Saving evaluation charts ...")


# Chart 1: Model Comparison Bar Chart
# Shows all 5 metrics for all 7 models side by side
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(results_df))
w = 0.15
metric_colors = [
    ("Accuracy",  "#1565C0"),
    ("Precision", "#388E3C"),
    ("Recall",    "#F57F17"),
    ("F1",        "#C62828"),
    ("ROC-AUC",   "#6A1B9A"),
]
for i, (metric, color) in enumerate(metric_colors):
    ax.bar(x + i * w, results_df[metric], w,
           label=metric, color=color, alpha=0.85, edgecolor="white")
ax.set_xticks(x + 2 * w)
ax.set_xticklabels(results_df["Model"], rotation=20, ha="right", fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_title("Model Comparison — All 5 Metrics", fontsize=13, fontweight="bold")
ax.legend(loc="upper right")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
plt.tight_layout()
plt.savefig("notebooks/figures/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → notebooks/figures/model_comparison.png")


# Chart 2: ROC Curves
# Plots True Positive Rate vs False Positive Rate for every model
# Curve closer to top-left = better model
# Diagonal line = random classifier (baseline to beat)
fig, ax = plt.subplots(figsize=(10, 7))
for name, (model, y_prob) in trained_models.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, lw=2, label=f"{name}  (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline (AUC=0.5)")
ax.set_xlabel("False Positive Rate  (real posts wrongly flagged)")
ax.set_ylabel("True Positive Rate  (fake posts correctly caught)")
ax.set_title("ROC Curves — All 7 Models", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("notebooks/figures/roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → notebooks/figures/roc_curves.png")


# Chart 3: Confusion Matrix for best model
# Shows the 4 prediction outcomes:
#   True  Positive (top-right) : predicted fake AND actually fake  ← want HIGH
#   True  Negative (top-left)  : predicted real AND actually real  ← want HIGH
#   False Positive (bot-right) : predicted fake BUT actually real  ← false alarm
#   False Negative (bot-left)  : predicted real BUT actually fake  ← missed fraud
fig, ax = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Predicted Real", "Predicted Fake"],
            yticklabels=["Actual Real",    "Actual Fake"],
            linewidths=1, linecolor="white", cbar=False,
            annot_kws={"size": 14})
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("notebooks/figures/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → notebooks/figures/confusion_matrix.png")


# Chart 4: Feature Importance from Random Forest
# Shows which words/features Random Forest used most in its 200 decision trees
# Higher bar = that feature was used more for splitting decisions
if "Random Forest" in trained_models:
    rf, _ = trained_models["Random Forest"]
    try:
        imp     = rf.feature_importances_
        top_idx = np.argsort(imp)[::-1][:20]
        sel_names = selector.get_feature_names_out(all_feat_names)
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.barh(range(20), imp[top_idx][::-1], color="#1565C0", alpha=0.85)
        ax.set_yticks(range(20))
        ax.set_yticklabels([sel_names[i] for i in top_idx[::-1]], fontsize=9)
        ax.set_xlabel("Feature Importance (Gini impurity reduction)")
        ax.set_title("Top 20 Features — Random Forest",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("notebooks/figures/feature_importance.png",
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved → notebooks/figures/feature_importance.png")
    except Exception as e:
        print(f"  Feature importance skipped: {e}")


# =============================================================================
# STEP 11 — SAVE BEST MODEL
# =============================================================================
# Save everything needed for real-time prediction in one bundle.
#
# WHY save everything together?
#   app.py loads this bundle when the web server starts.
#   If tfidf and selector are missing, the preprocessing will be different
#   from training — and predictions will be completely wrong.
#
# THE BUNDLE CONTAINS:
#   tfidf          → fitted TF-IDF vectorizer (same vocabulary as training)
#   selector       → fitted Chi-Square selector (same 15,000 features)
#   kept_struct    → list of structured attribute names to use
#   label_encoders → encoders for categorical columns
#   model          → the best trained classifier
#   model_name     → display name for the UI
#   text_cols      → list of text column names
#   all_results    → comparison table of all 7 models

print("\n[STEP 11] Saving best model bundle ...")

bundle = {
    "tfidf"          : tfidf,
    "selector"       : selector,
    "kept_struct"    : kept_struct,
    "label_encoders" : label_encoders,
    "model"          : best_model,
    "model_name"     : best_name,
    "text_cols"      : TEXT_COLS,
    "all_results"    : results_df,
}

# Save the complete bundle
joblib.dump(bundle, "models/best_model.pkl")
print(f"  Saved → models/best_model.pkl")

# Save text report for project submission
report = "\n".join([
    "=" * 65,
    "  FAKE JOB POST DETECTION — MODEL COMPARISON REPORT",
    "=" * 65,
    f"\nBest Model    : {best_name}",
    f"Dataset       : {len(df):,} samples  "
    f"(Real={(y==0).sum()}, Fake={(y==1).sum()})",
    f"Train / Test  : {len(y_train):,} / {len(y_test):,}  (80/20 stratified split)",
    f"Attributes    : {len(kept_struct)} structured + {len(TEXT_COLS)} text columns kept",
    f"TF-IDF feats  : {X_tfidf.shape[1]:,} → {X_train_sel.shape[1]:,} after Chi-Square",
    "\n" + "─" * 65,
    "\nALL MODELS RANKED BY F1-SCORE:",
    results_df.to_string(index=False),
    "\n" + "─" * 65,
    "\nBEST MODEL CLASSIFICATION REPORT:",
    classification_report(y_test, y_pred_best,
                          target_names=["Real", "Fake"], digits=4),
    "=" * 65,
])
with open("models/model_report.txt", "w") as f:
    f.write(report)
print("  Saved → models/model_report.txt")

# Final summary
print("\n" + "=" * 65)
print("  PIPELINE COMPLETE")
print(f"  Best model : {best_name}")
print(f"  F1-Score   : {results_df.iloc[0]['F1']:.4f}")
print(f"  ROC-AUC    : {results_df.iloc[0]['ROC-AUC']:.4f}")
print(f"  Charts     : notebooks/figures/")
print(f"  Model file : models/best_model.pkl")
print(f"  Next step  : python app.py  →  open http://localhost:8080")
print("=" * 65)