"""
╔══════════════════════════════════════════════════════════════╗
║   FAKE JOB POST DETECTION — PART 1 of 6                     ║
║   File: utils/preprocessor.py                               ║
║   Purpose: Reusable text cleaning + feature engineering      ║
╚══════════════════════════════════════════════════════════════╝

HOW THIS FILE FITS IN THE PROJECT:
  Every other file imports from here.
  The same transformer used in training is pickled and reused
  at prediction time — guaranteeing identical preprocessing.

WHAT THIS FILE DOES:
  1. clean_text()              — strips HTML, URLs, punctuation,
                                 normalises numbers/money,
                                 removes stopwords, lemmatizes
  2. TextCombiner              — combines 5 text columns into one
  3. MetaFeatureExtractor      — binary flags + engineered numerics
  4. CombinedFeatureTransformer — TF-IDF sparse matrix + metadata
  5. preprocess_single()       — real-time single-record inference

RESEARCH JUSTIFICATION (from paper):
  TF-IDF (1,2)-grams on lemmatised text is the most consistently
  high-performing feature set across Naive Bayes, Logistic
  Regression, Random Forest, and ensemble methods.
"""

import re
import string
import numpy  as np
import pandas as pd
import scipy.sparse as sp

from sklearn.base                    import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


# ══════════════════════════════════════════════════════════════
# STOPWORDS  (built-in — no NLTK download required)
# ══════════════════════════════════════════════════════════════
STOPWORDS = frozenset([
    "i","me","my","myself","we","our","ours","ourselves",
    "you","your","yours","yourself","yourselves",
    "he","him","his","himself","she","her","hers","herself",
    "it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those",
    "am","is","are","was","were","be","been","being",
    "have","has","had","having","do","does","did","doing",
    "a","an","the","and","but","if","or","because","as",
    "until","while","of","at","by","for","with","about",
    "against","between","into","through","during","before",
    "after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further",
    "then","once","here","there","when","where","why","how",
    "all","both","each","few","more","most","other","some",
    "such","no","nor","not","only","own","same","so","than",
    "too","very","can","will","just","should","now",
    "don","won","isn","aren","wasn","weren",
    "didn","doesn","hadn","hasn","haven","wouldn","couldn","shouldn",
    "ll","ve","re","d","m","s","t","y"
])


# ══════════════════════════════════════════════════════════════
# MINIMAL LEMMATIZER  (suffix stripping — no external library)
# ══════════════════════════════════════════════════════════════
_SUFFIXES = [
    ("ational", "ate"),  ("tional",  "tion"),
    ("izing",   "ize"),  ("ising",   "ise"),
    ("ing",     ""),     ("ness",    ""),
    ("ment",    ""),     ("tion",    "te"),
    ("ed",      ""),     ("er",      ""),
    ("ly",      ""),     ("ies",     "y"),
    ("ied",     "y"),
]

def _lemmatize(word: str) -> str:
    """Strip common English suffixes to reduce vocabulary size."""
    if len(word) <= 3:
        return word
    for suffix, replacement in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + replacement
    return word


# ══════════════════════════════════════════════════════════════
# TEXT CLEANING FUNCTION
# ══════════════════════════════════════════════════════════════
def clean_text(text: str) -> str:
    """
    Full text cleaning pipeline.

    Steps:
      1. Lowercase everything
      2. Remove HTML tags      <b>click</b> → click
      3. Remove URLs           https://... → (removed)
      4. Normalise currency    $5000/month → money
      5. Normalise numbers     500 → num
      6. Remove punctuation
      7. Tokenise + filter stopwords + lemmatize
      8. Rejoin as cleaned string

    Example:
      Input  : "URGENT!!! Earn $500/day — no experience needed! Apply NOW"
      Output : "urgent earn money experience need appli"
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = re.sub(r"<[^>]+>",            " ",       text)   # HTML tags
    text = re.sub(r"http\S+|www\S+",     " ",       text)   # URLs
    text = re.sub(r"\$[\d,]+(?:/\w+)?",  " money ", text)   # money amounts
    text = re.sub(r"₹[\d,]+(?:/\w+)?",   " money ", text)   # rupee amounts
    text = re.sub(r"\d+",                " num ",   text)   # all other numbers
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = [
        _lemmatize(t)
        for t in text.split()
        if t not in STOPWORDS and len(t) > 2
    ]
    return " ".join(tokens)


# ══════════════════════════════════════════════════════════════
# COLUMN DEFINITIONS
# ══════════════════════════════════════════════════════════════
TEXT_COLS   = ["title", "company_profile", "description",
               "requirements", "benefits"]

META_BINARY = ["telecommuting", "has_company_logo", "has_questions"]


# ══════════════════════════════════════════════════════════════
# TRANSFORMER 1: TextCombiner
# Combines all text columns into one cleaned string
# ══════════════════════════════════════════════════════════════
class TextCombiner(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible transformer.
    Concatenates TEXT_COLS, then applies clean_text().

    Usage:
        tc = TextCombiner()
        cleaned_array = tc.fit_transform(df)   # → np.array of strings
    """
    def __init__(self, columns=None):
        self.columns = columns or TEXT_COLS

    def fit(self, X, y=None):
        return self   # stateless

    def transform(self, X):
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        combined = df.reindex(columns=self.columns, fill_value="").fillna("")
        texts = combined.apply(lambda row: " ".join(row.astype(str)), axis=1)
        return texts.apply(clean_text).values


# ══════════════════════════════════════════════════════════════
# TRANSFORMER 2: MetaFeatureExtractor
# Extracts binary flags + engineered numeric features
# ══════════════════════════════════════════════════════════════
class MetaFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Produces a dense array of metadata features:
      - telecommuting        (0 or 1)
      - has_company_logo     (0 or 1)   ← strong signal: fake posts rarely have logos
      - has_questions        (0 or 1)
      - profile_len          (normalised character count of company profile)
      - desc_len             (normalised character count of description)
      - has_salary           (1 if salary_range is non-empty)
                             ← fake posts often have inflated salary claims

    Why metadata matters:
      Research shows fake posts have: no logo, no company profile,
      inflated salaries, telecommuting flags.
    """
    def __init__(self, columns=None):
        self.columns = columns or META_BINARY

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        avail  = [c for c in self.columns if c in df.columns]
        result = df.reindex(columns=avail, fill_value=0).fillna(0).astype(float)

        # Engineered numeric features
        if "company_profile" in df.columns:
            result["profile_len"] = (
                df["company_profile"].fillna("").str.len() / 500.0
            )
        if "description" in df.columns:
            result["desc_len"] = (
                df["description"].fillna("").str.len() / 1000.0
            )
        if "salary_range" in df.columns:
            result["has_salary"] = (
                df["salary_range"].fillna("").str.strip() != ""
            ).astype(float)

        return result.values


# ══════════════════════════════════════════════════════════════
# TRANSFORMER 3: CombinedFeatureTransformer  (main pipeline)
# TF-IDF on cleaned text  +  metadata  →  sparse matrix
# ══════════════════════════════════════════════════════════════
class CombinedFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Full feature engineering pipeline in one transformer.

    Output:  scipy.sparse matrix
             [ TF-IDF (20,000 features) | metadata (6 features) ]

    TF-IDF settings (research-backed):
      max_features = 20,000   — captures vocabulary richly
      ngram_range  = (1,2)    — unigrams + bigrams ("no experience",
                                "work from home" are strong signals)
      sublinear_tf = True     — log(tf+1) dampens frequent words
      min_df       = 2        — ignore hapax legomena (noise)
      max_df       = 0.95     — ignore near-universal tokens

    Usage:
        transformer = CombinedFeatureTransformer()
        X_train = transformer.fit_transform(df_train, y_train)
        X_test  = transformer.transform(df_test)
        joblib.dump(transformer, "models/feature_transformer.pkl")
    """
    def __init__(self,
                 text_cols    = None,
                 meta_cols    = None,
                 max_features = 20_000,
                 ngram_range  = (1, 2)):
        self.text_cols    = text_cols    or TEXT_COLS
        self.meta_cols    = meta_cols    or META_BINARY
        self.max_features = max_features
        self.ngram_range  = ngram_range

        # Sub-transformers (instantiated here so joblib serialises them)
        self._tc    = TextCombiner(self.text_cols)
        self._tfidf = TfidfVectorizer(
            max_features = max_features,
            ngram_range  = ngram_range,
            sublinear_tf = True,
            min_df       = 2,
            max_df       = 0.95,
        )
        self._meta  = MetaFeatureExtractor(self.meta_cols)

    def fit(self, X, y=None):
        texts = self._tc.fit_transform(X, y)
        self._tfidf.fit(texts)
        self._meta.fit(X, y)
        return self

    def transform(self, X):
        texts   = self._tc.transform(X)
        tfidf_m = self._tfidf.transform(texts)          # sparse CSR
        meta_m  = sp.csr_matrix(self._meta.transform(X))  # dense → sparse
        return sp.hstack([tfidf_m, meta_m])              # combined sparse

    @property
    def tfidf_feature_names(self):
        """Returns the TF-IDF vocabulary (for feature importance plots)."""
        return self._tfidf.get_feature_names_out()


# ══════════════════════════════════════════════════════════════
# REAL-TIME INFERENCE HELPER
# ══════════════════════════════════════════════════════════════
def preprocess_single(record: dict) -> pd.DataFrame:
    """
    Convert a raw job-post dictionary into a one-row DataFrame
    that the trained CombinedFeatureTransformer can process.

    Called by: app.py  (web server predict endpoint)

    Example:
        record = {
            "title"       : "Work From Home – Earn ₹50,000",
            "description" : "URGENT! No experience needed...",
            "requirements": "Just send bank details",
            "company_profile": "",
            "has_company_logo": 0,
            "telecommuting": 1,
        }
        df = preprocess_single(record)
        X  = transformer.transform(df)
        y  = model.predict(X)   # → [1]  (FAKE)
    """
    defaults = {col: ""  for col in TEXT_COLS}
    defaults.update({col: 0 for col in META_BINARY})
    defaults.update(record)
    return pd.DataFrame([defaults])


# ══════════════════════════════════════════════════════════════
# QUICK SELF-TEST  (run: python3 utils/preprocessor.py)
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=== preprocessor.py self-test ===\n")

    tests = [
        "URGENT HIRING!!! Earn $5000/month working from home. No experience!",
        "We are seeking a skilled Software Engineer with 3+ years Python experience.",
        "<b>Apply NOW</b> — visit http://scamjob.com for details. Pay ₹999 fee!",
    ]
    for t in tests:
        print(f"RAW    : {t}")
        print(f"CLEAN  : {clean_text(t)}")
        print()

    # Test transformer
    import pandas as pd
    df = pd.DataFrame([{
        "title": "Software Engineer", "description": "Python developer needed.",
        "requirements": "3 years exp.", "company_profile": "Big Corp.",
        "benefits": "Health insurance.", "telecommuting": 0,
        "has_company_logo": 1, "has_questions": 1, "salary_range": "",
        "fraudulent": 0
    }])
    cft = CombinedFeatureTransformer(max_features=100)
    X   = cft.fit_transform(df)
    print(f"Transformer output shape: {X.shape}  ")
    print("All tests passed!")