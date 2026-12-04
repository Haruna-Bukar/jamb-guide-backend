"""
How /chat works:
  1. Look for a match in the Google Sheet "brain" (verified answers).
  2. If nothing matches, ask Gemini with a strict prompt (AI answer).
"""

import json
import os
import re
import time
from difflib import SequenceMatcher

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Read values from the .env file (on Render we use Environment Variables instead)
load_dotenv()

SHEET_URL = os.getenv("SHEET_URL", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# How long (in seconds) we keep the sheet in memory before downloading it again.
# This makes replies faster and avoids hitting Google on every message.
CACHE_SECONDS = 300

app = FastAPI(title="JAMB Guide API")

# Allow the mobile app to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------
# 1. LOADING THE GOOGLE SHEET BRAIN
# ---------------------------------------------------------------
_brain_cache = {"rows": [], "loaded_at": 0.0}


def clean_text(text: str) -> str:
    """Lowercase, remove apostrophes, turn punctuation into spaces."""
    text = str(text).lower().replace("'", "").replace("\u2019", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip()


def load_brain():
    """Return the list of Q&A rows from the sheet (cached for a few minutes)."""
    now = time.time()
    cache_is_fresh = (now - _brain_cache["loaded_at"]) < CACHE_SECONDS
    if _brain_cache["rows"] and cache_is_fresh:
        return _brain_cache["rows"]

    try:
        df = pd.read_csv(SHEET_URL)
        df = df.fillna("")
        rows = []
        for _, r in df.iterrows():
            keywords = [k.strip() for k in str(r["keywords"]).split(",") if k.strip()]
            rows.append(
                {
                    "question": str(r["question"]),
                    "answer": str(r["answer"]),
                    "question_clean": clean_text(r["question"]),
                    # each keyword as plain clean text (used for near-exact matching)
                    "keyword_texts": [clean_text(k) for k in keywords],
                    # each keyword as a set of clean words (used for word matching)
                    "keywords": [set(clean_text(k).split()) for k in keywords],
                }
            )
        _brain_cache["rows"] = rows
        _brain_cache["loaded_at"] = now
    except Exception as error:
        # If Google is down, keep using the old copy if we have one
        print("Could not load sheet:", error)

    return _brain_cache["rows"]


# Words that appear in almost every question. They do NOT count as evidence
# that a sheet row answers the question (this stopped the "same answer every time" problem).
GENERIC_WORDS = set("""
a an the is are was were be am do does did can could should would will shall may might
i me my mine we our you your it its this that these those there here
how what when where which who whom why
to of in on at for from with without by about as into over under
and or but if so than then also not no yes
please pls tell show give help know need want get got make use using like
jamb utme
""".split())

MIN_COVERAGE = 0.7  # at least 70% of the meaningful words must be explained by the row


def meaningful_words(text: str):
    """The words in a message that actually carry meaning."""
    return {w for w in clean_text(text).split() if w not in GENERIC_WORDS}


def search_brain(user_message: str):
    """
    Find the best matching row, or (None, 0, 0.0) so the app falls back to Gemini.

    Rule 1: if the message is almost the same as a row's question or keyword,
            use that row.
    Rule 2: otherwise match on meaningful words. A keyword matches when all of its
            meaningful words are in the message. The row is used only if its matched
            words cover at least half of the message's meaningful words.
    """
    msg_clean = clean_text(user_message)
    msg_words = meaningful_words(user_message)
    rows = load_brain()

    # Rule 1: near-exact match
    for row in rows:
        for text in [row["question_clean"]] + row["keyword_texts"]:
            if text and SequenceMatcher(None, msg_clean, text).ratio() >= 0.85:
                return row, 10, 1.0

    if not msg_words:
        return None, 0, 0.0

    # Rule 2: meaningful word matching
    best_row, best_score, best_cov = None, 0, 0.0
    for row in rows:
        matched_words = set()
        score = 0
        for words in row["keywords"]:
            key_words = {w for w in words if w not in GENERIC_WORDS}
            if key_words and key_words.issubset(msg_words):
                matched_words |= key_words
                score += len(key_words)
        if score == 0:
            continue
        coverage = len(matched_words & msg_words) / len(msg_words)
        if coverage >= MIN_COVERAGE and (coverage, score) > (best_cov, best_score):
            best_row, best_score, best_cov = row, score, coverage

    return best_row, best_score, best_cov


# ---------------------------------------------------------------
# 2. GEMINI FALLBACK
# ---------------------------------------------------------------
GEMINI_PROMPT = """You are JAMB Guide Assistant, a helpful student assistant for Nigerian students.
You are NOT affiliated with JAMB. Never claim you are JAMB official.
Only answer about JAMB, WAEC, NECO, admission, CAPS, NAUB clearance.
If the question is about something else, politely say you can only help with JAMB and admission topics.
If you are not sure, say: "Please confirm on jamb.gov.ng or efacility.jamb.gov.ng"
Never invent JAMB cut-off marks, dates, or fees. If you don't know, say you don't know.
Answer in simple, short English for a Nigerian student. Max 3 sentences.

User question: {user_message}

Return ONLY JSON like this:
{{"answer": "your answer here", "source": "gemini", "confidence": "high/medium/low"}}
"""

SAFE_FALLBACK = (
    "Sorry, I could not get an answer right now. "
    "Please confirm on jamb.gov.ng or efacility.jamb.gov.ng"
)


def ask_gemini(user_message: str):
    """Ask Gemini. Returns (answer, confidence)."""
    if not GEMINI_API_KEY:
        return SAFE_FALLBACK, "low"

    try:
        from google import genai  # imported here so the app still starts without it

        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=GEMINI_PROMPT.format(user_message=user_message),
        )

        # Remove ```json and ``` if Gemini adds them, then read the JSON
        raw = (response.text or "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)

        confidence = str(data.get("confidence", "low")).lower()
        if confidence not in ("high", "medium", "low"):
            confidence = "low"
        return str(data["answer"]), confidence

    except Exception as error:
        print("Gemini error:", error)
        return SAFE_FALLBACK, "low"


# ---------------------------------------------------------------
# 3. ENDPOINTS
# ---------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)


@app.get("/")
def home():
    return {"status": "ok", "message": "JAMB Guide API is running"}


@app.post("/chat")
def chat(body: ChatRequest):
    user_message = body.message.strip()

    # Step 1: look in the Google Sheet
    row, score, coverage = search_brain(user_message)
    if row is not None:
        return {
            "reply": row["answer"],
            "source": "sheet",
            "confidence": "high" if coverage >= 0.75 else "medium",
        }

    # Step 2: nothing found, so ask Gemini
    answer, confidence = ask_gemini(user_message)
    return {"reply": answer, "source": "gemini", "confidence": confidence}


@app.get("/guides")
def guides():
    """Static guides list. We will fill in the verified steps later."""
    return [
        {
            "id": "caps",
            "title": "CAPS Guide",
            "steps": [
                "Open efacility.jamb.gov.ng (use Desktop Site on your phone).",
                "Log in to your JAMB profile.",
                "Open Check Admission Status / CAPS.",
                "View your offer and click Accept or Reject.",
            ],
        },
        {"id": "admission-letter", "title": "Admission Letter Guide", "steps": []},
        {"id": "waec-result", "title": "WAEC Result Guide", "steps": []},
        {"id": "naub-clearance", "title": "NAUB Clearance Guide", "steps": []},
    ]


@app.get("/reload")
def reload_sheet():
    """Force the API to download the sheet again (handy after you edit it)."""
    _brain_cache["loaded_at"] = 0.0
    return {"status": "ok", "rows_loaded": len(load_brain())}


@app.get("/match")
def match_debug(q: str):
    """Test helper: shows which sheet row (if any) a question would match."""
    row, score, coverage = search_brain(q)
    return {
        "question": q,
        "matched_row": row["question"] if row else None,
        "score": score,
        "coverage": round(coverage, 2),
        "result": "sheet" if row else "gemini",
    }