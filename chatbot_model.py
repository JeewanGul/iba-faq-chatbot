"""
chatbot_model.py - IBA Sukkur FAQ Chatbot
Smart NLP engine: TF-IDF + Logistic Regression + Cosine Similarity
With fuzzy/semantic matching — not just keyword lookup
"""

import numpy as np
import pandas as pd
import string
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity

from faq_data import FAQ_DATA

# ── Stopwords ──────────────────────────────────────────────────
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "about", "as", "into", "through",
    "during", "this", "that", "these", "those", "i", "me", "my", "we",
    "our", "you", "your", "it", "its", "and", "or", "but", "no",
    "please", "kindly", "tell", "give", "let", "know"
}

# ── Out-of-scope: clearly unrelated topics ────────────────────
OUT_OF_SCOPE_TOPICS = [
    r"\b(cricket|football|hockey|ipl|psl|match|score|team|player)\b",
    r"\b(recipe|cook|food|eat|restaurant|dinner|lunch|breakfast)\b",
    r"\b(movie|film|actor|actress|bollywood|hollywood|netflix)\b",
    r"\b(weather|temperature|rain|sunny|forecast)\b",
    r"\b(joke|funny|laugh|comedy|meme)\b",
    r"\b(capital of|president of|prime minister of|currency of)\b",
    r"\b(python tutorial|javascript|html|css|programming language)\b(?!.*iba)",
    r"\b(stock|bitcoin|crypto|forex|investment)\b",
    r"\b(love|relationship|girlfriend|boyfriend|marriage|dating)\b",
    r"\b(who is (elon|bill|mark|steve|jeff|modi|trump|biden|imran))\b",
]

def is_out_of_scope(text: str) -> bool:
    text_lower = text.lower()
    # If it mentions IBA/Sukkur/university it's in scope
    if any(kw in text_lower for kw in ["iba", "sukkur", "university", "college", "department",
                                         "semester", "exam", "admission", "faculty", "cs", "cgpa",
                                         "fee", "hostel", "scholarship", "course", "grade", "marks",
                                         "attendance", "teacher", "professor", "lecture", "lab",
                                         "portal", "lms", "cms", "chatbot", "jeewan", "jameela", "aisha"]):
        return False
    # Check clearly off-topic patterns
    for pattern in OUT_OF_SCOPE_TOPICS:
        if re.search(pattern, text_lower):
            return True
    return False

def preprocess(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def expand_query(text: str) -> str:
    """Add synonyms to improve matching."""
    synonyms = {
        "teacher": "professor instructor faculty",
        "teachers": "professors instructors faculty",
        "prof": "professor",
        "sir": "professor teacher",
        "madam": "professor teacher",
        "hod": "head of department",
        "ai": "artificial intelligence",
        "cs": "computer science",
        "gpa": "cgpa grade points",
        "absent": "absence absences attendance",
        "fail": "f grade failing",
        "pass": "passing marks grade",
        "marks": "marks score percentage grade",
        "percentage": "percent marks grade",
        "scholarship": "scholarship financial aid",
        "fee": "fee fees tuition charges",
        "hostel": "hostel accommodation dorm",
        "library": "library books reading",
        "result": "result grade cgpa marks",
        "ismail": "ismail mangrio coordinator",
        "mujtaba": "mujtaba shaikh hod head",
        "daudpota": "daudpota dean faculty",
        "mangrio": "mangrio coordinator cs",
    }
    words = text.lower().split()
    expanded = list(words)
    for word in words:
        if word in synonyms:
            expanded.extend(synonyms[word].split())
    return " ".join(expanded)


class FAQChatbot:
    def __init__(self):
        self.df = pd.DataFrame(FAQ_DATA)
        # Store original for display
        self.questions = self.df["question"].tolist()
        self.answers = self.df["answer"].tolist()
        self.intents = self.df["intent"].tolist()

        # Preprocess + expand for better matching
        self.df["processed"] = self.df["question"].apply(lambda x: expand_query(preprocess(x)))

        # TF-IDF with character n-grams for fuzzy matching
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=8000,
            analyzer='word',
            sublinear_tf=True,
        )
        self.X = self.vectorizer.fit_transform(self.df["processed"])
        self.y = self.df["intent"]

        # Logistic Regression
        self.clf = LogisticRegression(max_iter=1000, C=2.0, solver='lbfgs')
        self.clf.fit(self.X, self.y)

        self.metrics = self._compute_metrics()

    def _compute_metrics(self) -> dict:
        y_pred = self.clf.predict(self.X)
        y_true = self.y
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        report = classification_report(y_true, y_pred, zero_division=0)
        return {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "report": report,
            "eval_method": "Training Set Evaluation (Prototype)"
        }

    def get_response(self, user_input: str) -> dict:
        user_input = user_input.strip()

        # ── Greeting ─────────────────────────────────────────
        if re.match(r'^(hello|hi|hey|salam|assalam|helo|hii|helo|good morning|good evening|good afternoon)[\s!.]*$', user_input.lower()):
            return {
                "answer": "Hello! 👋 Welcome to the IBA Sukkur FAQ Chatbot. Ask me anything about admissions, courses, grading, fees, faculty, exams, scholarships, hostel, and more!",
                "confidence": 100.0, "matched_question": None,
                "method": "Greeting", "found": True, "out_of_scope": False
            }

        # ── Out-of-scope ──────────────────────────────────────
        if is_out_of_scope(user_input):
            return {
                "answer": "I'm sorry, I can only answer questions related to Sukkur IBA University. Please ask about admissions, courses, fees, faculty, exams, grading, or other university topics.",
                "confidence": 0.0, "matched_question": None,
                "method": "Out-of-Scope", "found": False, "out_of_scope": True
            }

        # ── Preprocess + expand user query ────────────────────
        processed = expand_query(preprocess(user_input))
        vec_input = self.vectorizer.transform([processed])

        # ── Cosine Similarity (primary — more robust for short queries) ──
        sims = cosine_similarity(vec_input, self.X)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        # ── Logistic Regression (secondary — for intent classification) ──
        proba = self.clf.predict_proba(vec_input)[0]
        max_proba = float(max(proba))
        predicted_intent = self.clf.predict(vec_input)[0]

        # Decide which method wins
        if best_sim >= 0.15:
            # Use cosine similarity top match
            return {
                "answer": self.answers[best_idx],
                "confidence": round(best_sim * 100, 1),
                "matched_question": self.questions[best_idx],
                "method": "Cosine Similarity",
                "found": True, "out_of_scope": False
            }
        elif max_proba >= 0.20:
            # Use LR intent → pick best within that intent
            intent_mask = self.df["intent"] == predicted_intent
            intent_df = self.df[intent_mask]
            intent_vecs = self.X[intent_mask.values]
            intent_sims = cosine_similarity(vec_input, intent_vecs)[0]
            best_intent_idx = int(np.argmax(intent_sims))
            answer = intent_df.iloc[best_intent_idx]["answer"]
            matched_q = intent_df.iloc[best_intent_idx]["question"]
            return {
                "answer": answer,
                "confidence": round(max_proba * 100, 1),
                "matched_question": matched_q,
                "method": "Logistic Regression",
                "found": True, "out_of_scope": False
            }

        # ── Nothing matched ───────────────────────────────────
        return {
            "answer": "I'm sorry, I don't have specific information about that. Please contact Sukkur IBA University:\n📞 071-5644000 | ✉️ info@iba-suk.edu.pk | 🌐 www.iba-suk.edu.pk",
            "confidence": 0.0, "matched_question": None,
            "method": "None", "found": False, "out_of_scope": False
        }
