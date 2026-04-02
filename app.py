"""
app.py -- Fake Job Post Detection Web Application
==================================================
Runs a lightweight HTTP server using Python's built-in http.server.
No Flask or Streamlit required -- works anywhere Python 3.8+ is installed.

HOW TO RUN:
  cd fake-job-detection
  python app.py
  Then open: http://localhost:8080

ENDPOINTS:
  GET  /         -> serves frontend/index.html
  POST /predict  -> accepts JSON job post, returns prediction
  GET  /health   -> {"status": "ok", "model": "..."}
  GET  /stats    -> model metadata

HOW PREDICTION WORKS:
  1. Browser sends POST /predict with JSON job post data
  2. preprocess_single() converts dict to one-row DataFrame
  3. tfidf.transform()   converts text to TF-IDF numbers
  4. selector.transform() keeps only the best 15,000 features
  5. model.predict_proba() returns [P(real), P(fake)]
  6. detect_signals()    adds rule-based red flag warnings
  7. JSON response sent back to browser in under 50ms
"""

import sys
import os
import json
import re
import time
import traceback
import scipy.sparse as sp
import numpy as np
import pandas as pd

from http.server import HTTPServer, BaseHTTPRequestHandler

# Add project root to path so utils/ can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
from utils.preprocessor import clean_text


# =============================================================================
# LOAD MODEL BUNDLE
# =============================================================================
# The bundle was saved by train_and_evaluate.py and contains:
#   tfidf          -> fitted TF-IDF vectorizer
#   selector       -> fitted Chi-Square feature selector
#   kept_struct    -> list of structured attribute names used in training
#   label_encoders -> encoders for categorical columns
#   model          -> the best trained classifier
#   model_name     -> string name for display
#   text_cols      -> list of text column names

_BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_BASE, "models", "best_model.pkl")

print(f"\nLoading model from: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    print("models/best_model.pkl not found!")
    print("Run: python notebooks/train_and_evaluate.py  first")
    sys.exit(1)

_bundle        = joblib.load(MODEL_PATH)
TFIDF          = _bundle["tfidf"]           # TF-IDF vectorizer
SELECTOR       = _bundle["selector"]        # Chi-Square selector
MODEL          = _bundle["model"]           # best classifier
MODEL_NAME     = _bundle["model_name"]      # e.g. "Logistic Regression"
TEXT_COLS      = _bundle.get("text_cols",   # text columns used in training
                   ["title","company_profile","description",
                    "requirements","benefits","salary_range"])
KEPT_STRUCT    = _bundle.get("kept_struct", [])   # structured cols kept
LABEL_ENCODERS = _bundle.get("label_encoders", {})

print(f"Model loaded: {MODEL_NAME}")
print(f"Text columns : {TEXT_COLS}")
print(f"Struct attrs : {KEPT_STRUCT}\n")


# =============================================================================
# OPTIONAL BERT MODEL (loaded on demand)
# =============================================================================

_BERT_DIR = os.path.join(_BASE, "models", "bert")
_BERT = {
    "model": None,
    "tokenizer": None,
    "device": None,
    "ready": False,
    "error": None,
}

def _bert_available() -> bool:
    return os.path.isdir(_BERT_DIR)

def _load_bert():
    if _BERT["ready"] or _BERT["error"]:
        return
    if not _bert_available():
        _BERT["error"] = (
            "BERT model not found. Run: python notebooks/train_bert.py"
        )
        return
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except Exception:
        _BERT["error"] = (
            "BERT dependencies missing. Install: pip install torch transformers"
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(_BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(_BERT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    _BERT.update({
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "ready": True,
        "error": None,
    })

def _bert_label_indices(model) -> tuple:
    """
    Returns (real_idx, fake_idx) based on model.config.id2label if available.
    Defaults to (0, 1) if labels are not explicit.
    """
    fake_idx = 1
    real_idx = 0
    id2label = getattr(model.config, "id2label", None)
    if isinstance(id2label, dict):
        for idx, label in id2label.items():
            if "fake" in str(label).lower():
                fake_idx = int(idx)
                real_idx = 1 - fake_idx
                break
    return real_idx, fake_idx

def _combine_text_for_bert(data: dict) -> str:
    parts = []
    for col in TEXT_COLS:
        val = str(data.get(col, "")).strip()
        if val:
            parts.append(val)
    return " ".join(parts)

def _bert_predict(text: str) -> dict:
    _load_bert()
    if not _BERT["ready"]:
        return {"error": _BERT["error"] or "BERT not available"}

    import torch
    tokenizer = _BERT["tokenizer"]
    model = _BERT["model"]
    device = _BERT["device"]

    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    real_idx, fake_idx = _bert_label_indices(model)
    real_p = float(probs[real_idx])
    fake_p = float(probs[fake_idx])

    return {
        "fake_prob": fake_p,
        "real_prob": real_p,
    }


# =============================================================================
# PREPROCESSING FOR REAL-TIME PREDICTION
# =============================================================================
# This must produce the EXACT SAME features as training.
# Steps:
#   1. Combine all text columns into one cleaned string
#   2. Apply TF-IDF transform (same vocabulary as training)
#   3. Encode structured attributes (same encoders as training)
#   4. Combine TF-IDF + structured into one matrix
#   5. Apply Chi-Square selector (same feature subset as training)

def preprocess_for_prediction(data: dict):
    """
    Convert a raw job post dictionary into the feature matrix
    expected by the trained model.

    Parameters:
        data : dict with keys matching column names
               (title, description, requirements, etc.)

    Returns:
        X_sel : sparse feature matrix ready for model.predict()
    """
    # --- Step 1: Combine and clean all text columns ---
    parts = []
    for col in TEXT_COLS:
        val = str(data.get(col, "")).strip()
        if val:
            parts.append(clean_text(val))
    combined_text = " ".join(parts)

    # --- Step 2: TF-IDF transform ---
    # transform() uses the same vocabulary learned during training
    # Do NOT call fit() here -- that would create a different vocabulary
    X_tfidf = TFIDF.transform([combined_text])   # shape: (1, 20000)

    # --- Step 3: Encode structured attributes ---
    if KEPT_STRUCT:
        struct_vals = []
        for col in KEPT_STRUCT:
            val = data.get(col, 0)
            if col in LABEL_ENCODERS:
                # encode categorical string to number using same encoder
                le = LABEL_ENCODERS[col]
                str_val = str(val) if val else "MISSING"
                # handle unseen categories gracefully
                if str_val in le.classes_:
                    encoded = le.transform([str_val])[0]
                else:
                    encoded = 0
                struct_vals.append(float(encoded))
            else:
                # binary column -- just convert to float
                struct_vals.append(float(val) if val else 0.0)

        X_struct = sp.csr_matrix(np.array(struct_vals).reshape(1, -1))
        X = sp.hstack([X_tfidf, X_struct])
    else:
        X = X_tfidf

    # --- Step 4: Chi-Square feature selection ---
    # Apply same selector as training -- drops the same low-scoring features
    X_sel = SELECTOR.transform(X)

    return X_sel


# =============================================================================
# RISK SIGNAL DETECTION  (rule-based layer on top of ML)
# =============================================================================
# These rule-based checks run in parallel with the ML prediction.
# They provide human-readable explanations shown in the UI.

def detect_signals(data: dict) -> list:
    """
    Detect red-flag patterns in the raw job post text.
    Returns a list of warning strings shown to the user.
    """
    signals = []

    # Combine all text fields for pattern matching
    txt = " ".join([
        str(data.get("title",           "")).lower(),
        str(data.get("description",     "")).lower(),
        str(data.get("requirements",    "")).lower(),
        str(data.get("benefits",        "")).lower(),
        str(data.get("salary_range",    "")).lower(),
    ])

    # Urgency language -- pressure tactics used by scammers
    if re.search(
        r"urgent|urgently|apply immediately|apply now|limited slots|"
        r"act fast|today only|hurry|last chance|dont miss",
        txt
    ):
        signals.append("Urgency language detected (pressure tactics)")

    # No-experience claims -- used to attract desperate job seekers
    if re.search(
        r"no experience|no qualification|no degree|no skill|"
        r"anyone can|absolutely anyone|training provided free",
        txt
    ):
        signals.append("No-experience / no-qualification claims")

    # Exaggerated earnings -- common scam bait
    if re.search(
        r"earn rs|earn \$|rs[\s.]*[\d,]+|guaranteed income|"
        r"unlimited earn|earn daily|easy money|make money",
        txt
    ):
        signals.append("Exaggerated or guaranteed earnings claimed")

    # Payment requests -- biggest red flag of all
    if re.search(
        r"registration fee|security deposit|pay.*join|wire transfer|"
        r"refundable deposit|processing fee|advance payment|joining fee",
        txt
    ):
        signals.append("Payment / fee request -- MAJOR RED FLAG")

    # Informal contact channels -- scammers avoid official email
    if re.search(
        r"whatsapp|telegram|gmail\.com|yahoo\.com|hotmail\.com",
        txt
    ):
        signals.append("Unprofessional contact channel (WhatsApp/Gmail)")

    # Confidentiality demand -- hiding the scam
    if re.search(
        r"keep.*confidential|do not share|secret.*job|confidential.*opport",
        txt
    ):
        signals.append("Job confidentiality demand -- suspicious")

    # Missing metadata signals
    if not str(data.get("company_profile", "")).strip():
        signals.append("Missing company profile")

    if not int(data.get("has_company_logo", 1)):
        signals.append("No company logo present")

    return signals


# =============================================================================
# FULL PREDICTION FUNCTION
# =============================================================================

def predict(data: dict, model_choice: str = "classic") -> dict:
    """
    Complete prediction pipeline for one job post.

    Parameters:
        data : dict with job post fields

    Returns:
        dict with keys:
          label        -- "FAKE" or "REAL"
          is_fake      -- bool
          fake_prob    -- float 0-100
          real_prob    -- float 0-100
          confidence   -- float 0-100 (prob of predicted class)
          risk_signals -- list of warning strings
          model_used   -- model name string
          latency_ms   -- prediction time in milliseconds
    """
    t0 = time.perf_counter()

    model_choice = (model_choice or "classic").lower()

    if model_choice in ("bert", "transformer"):
        combined_text = _combine_text_for_bert(data)
        bert_out = _bert_predict(combined_text)
        if "error" in bert_out:
            return {"error": bert_out["error"]}

        fake_p = bert_out["fake_prob"]
        real_p = bert_out["real_prob"]
        pred = 1 if fake_p >= 0.5 else 0
        model_used = "BERT"
    else:
        # Preprocess and get feature matrix
        X_sel = preprocess_for_prediction(data)

        # Model prediction
        pred = MODEL.predict(X_sel)[0]          # 0 = real, 1 = fake

        try:
            prob   = MODEL.predict_proba(X_sel)[0]
            fake_p = float(prob[1])
            real_p = float(prob[0])
        except Exception:
            fake_p = float(pred)
            real_p = 1.0 - fake_p
        model_used = MODEL_NAME

    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Rule-based risk signals
    signals    = detect_signals(data)
    label      = "FAKE" if pred == 1 else "REAL"
    confidence = fake_p if pred == 1 else real_p

    return {
        "label"       : label,
        "is_fake"     : bool(pred == 1),
        "fake_prob"   : round(fake_p    * 100, 1),
        "real_prob"   : round(real_p    * 100, 1),
        "confidence"  : round(confidence * 100, 1),
        "risk_signals": signals,
        "model_used"  : model_used,
        "latency_ms"  : round(elapsed_ms, 2),
    }


# =============================================================================
# FRONTEND LOADER
# =============================================================================

_FRONTEND_PATH = os.path.join(_BASE, "frontend", "index.html")

def get_frontend() -> str:
    """Load and return the frontend HTML file."""
    if os.path.exists(_FRONTEND_PATH):
        with open(_FRONTEND_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return (
        "<html><body style='font-family:sans-serif;padding:2rem'>"
        "<h2>Frontend not found</h2>"
        "<p>Make sure <code>frontend/index.html</code> exists.</p>"
        "</body></html>"
    )


# =============================================================================
# HTTP REQUEST HANDLER
# =============================================================================

class JobDetectorHandler(BaseHTTPRequestHandler):
    """
    Handles three HTTP endpoints:
      GET  /         -> frontend HTML
      POST /predict  -> ML prediction
      GET  /health   -> health check
      GET  /stats    -> model info
    """

    def log_message(self, fmt, *args):
        # Custom minimal log -- shows prediction results
        pass

    def _send_response(self, code: int, content_type: str, body):
        body_bytes = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type",   content_type)
        self.send_header("Content-Length", str(len(body_bytes)))
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body_bytes)

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ── GET requests ─────────────────────────────────────────────────────
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_response(200, "text/html; charset=utf-8",
                                get_frontend())

        elif self.path == "/health":
            self._send_response(200, "application/json",
                                json.dumps({
                                    "status": "ok",
                                    "model" : MODEL_NAME,
                                    "ready" : True,
                                }))

        elif self.path == "/stats":
            self._send_response(200, "application/json",
                                json.dumps({
                                    "model_name" : MODEL_NAME,
                                    "status"     : "ready",
                                    "text_cols"  : TEXT_COLS,
                                    "struct_cols": KEPT_STRUCT,
                                    "bert_ready" : _bert_available(),
                                }))
        else:
            self._send_response(404, "text/plain", "404 Not Found")

    # ── POST /predict ─────────────────────────────────────────────────────
    def do_POST(self):
        if self.path == "/predict":
            try:
                length   = int(self.headers.get("Content-Length", 0))
                raw_body = self.rfile.read(length)
                data     = json.loads(raw_body.decode("utf-8"))
                model_choice = data.get("model")
                result   = predict(data, model_choice=model_choice)

                if "error" in result:
                    self._send_response(503, "application/json",
                                       json.dumps(result))
                    return

                # Print prediction to terminal for monitoring
                print(f"  [{result['label']}] fake={result['fake_prob']}%  "
                      f"latency={result['latency_ms']}ms  "
                      f"signals={len(result['risk_signals'])}")

                self._send_response(200, "application/json",
                                   json.dumps(result))

            except json.JSONDecodeError as e:
                self._send_response(400, "application/json",
                                   json.dumps({"error": f"Invalid JSON: {e}"}))
            except Exception as e:
                self._send_response(500, "application/json",
                                   json.dumps({
                                       "error": str(e),
                                       "trace": traceback.format_exc(),
                                   }))
        else:
            self._send_response(404, "text/plain", "404 Not Found")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    PORT   = int(os.environ.get("PORT", 8080))
    server = HTTPServer(("0.0.0.0", PORT), JobDetectorHandler)

    print("=" * 60)
    print("  JobGuard AI -- Fake Job Post Detector")
    print("=" * 60)
    print(f"  URL    : http://localhost:{PORT}")
    print(f"  Model  : {MODEL_NAME}")
    print(f"  Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
