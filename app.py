import streamlit as st
import time
from chatbot_model import FAQChatbot

st.set_page_config(page_title="IBA FAQ Chatbot", page_icon="🤖", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #f0f4f8; }
.chat-header {
    background: linear-gradient(135deg, #1a3a5c, #2e6da4);
    color: white; padding: 20px 25px; border-radius: 12px;
    margin-bottom: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}
.chat-header h1 { margin: 0; font-size: 1.6rem; }
.chat-header p  { margin: 5px 0 0 0; font-size: 0.9rem; opacity: 0.85; }
.user-msg {
    background: #2e6da4; color: white; padding: 12px 16px;
    border-radius: 18px 18px 4px 18px; margin: 8px 0 8px 15%;
    font-size: 0.95rem;
}
.bot-msg {
    background: white; color: #1a1a2e; padding: 12px 16px;
    border-radius: 18px 18px 18px 4px; margin: 8px 15% 8px 0;
    font-size: 0.95rem; border-left: 4px solid #2e6da4;
    white-space: pre-line;
}
.bot-meta { font-size: 0.72rem; color: #999; margin: 2px 0 10px 4px; }
.metric-card {
    background: white; border-radius: 10px; padding: 15px;
    text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    margin-bottom: 10px;
}
.metric-value { font-size: 2rem; font-weight: bold; color: #2e6da4; }
.metric-label { font-size: 0.85rem; color: #666; margin-top: 4px; }
/* Make form submit button look good */
div[data-testid="stForm"] button[type="submit"] {
    border-radius: 25px !important;
    background: linear-gradient(135deg, #1a3a5c, #2e6da4) !important;
    color: white !important; border: none !important;
    padding: 10px 30px !important; font-size: 1rem !important;
    width: 100% !important;
}
.stTextInput > div > div > input {
    border-radius: 25px !important; border: 2px solid #2e6da4 !important;
    padding: 10px 20px !important; font-size: 0.95rem !important;
}
section[data-testid="stSidebar"] { background: #1a3a5c; }
section[data-testid="stSidebar"] * { color: white !important; }
section[data-testid="stSidebar"] button {
    background: rgba(255,255,255,0.15) !important;
    border-radius: 8px !important; border: none !important;
    width: 100% !important; text-align: left !important;
    padding: 8px 12px !important; margin-bottom: 4px !important;
    cursor: pointer !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_chatbot():
    return FAQChatbot()

with st.spinner("🔄 Loading AI model..."):
    chatbot = load_chatbot()

# ── Session state ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "bot",
        "text": "👋 Hello! I'm the **IBA Sukkur FAQ Chatbot**. Ask me anything about admissions, courses, grading, faculty, fees, exams, scholarships, and more!",
        "meta": None
    }]
if "pending" not in st.session_state:
    st.session_state.pending = ""

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 IBA FAQ Chatbot")
    st.markdown("**Course:** CSC-350 – AI")
    st.markdown("**University:** Sukkur IBA")
    st.markdown("---")
    st.markdown("### 👥 Group Members")
    st.markdown("• Jeewan Gul [023-23-0098]")
    st.markdown("• Jameela [053-23-0020]")
    st.markdown("• Aisha Naz [053-23-0002]")
    st.markdown("---")
    st.markdown("### 💡 Try These")
    samples = [
        "What is the grading system?",
        "How many absences are allowed?",
        "What is the marks distribution?",
        "Who is HoD of CS?",
        "Who teaches AI at IBA?",
        "Who is Nimra Mughal?",
        "What is Sindh Talent Hunt?",
        "Who made this chatbot?",
        "What happens if I cheat?",
        "How to apply for admission?",
    ]
    for q in samples:
        if st.button(q, key=f"sb_{q}"):
            st.session_state.pending = q
            st.rerun()
    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = [{
            "role": "bot", "text": "Chat cleared! Ask me anything about IBA Sukkur.", "meta": None
        }]
        st.session_state.pending = ""
        st.rerun()

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div class="chat-header">
    <h1>🤖 Intelligent FAQ Chatbot — Sukkur IBA University</h1>
    <p>Artificial Intelligence (CSC-350) · Department of Computer Science · Group: Jeewan Gul, Jameela, Aisha Naz</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Model Performance", "ℹ️ About"])

with tab1:
    # ── Process pending (from sidebar buttons) ────────────────
    if st.session_state.pending:
        query = st.session_state.pending
        st.session_state.pending = ""
        st.session_state.messages.append({"role": "user", "text": query, "meta": None})
        result = chatbot.get_response(query)
        if result["found"]:
            meta = f"✅ {result['method']} | {result['confidence']}%"
            if result.get("matched_question"):
                meta += f" | Matched: \"{result['matched_question']}\""
        else:
            meta = "⚠️ Out of scope." if result["out_of_scope"] else "⚠️ No match found."
        st.session_state.messages.append({"role": "bot", "text": result["answer"], "meta": meta})

    # ── Chat display ──────────────────────────────────────────
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg">👤 {msg["text"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-msg">🤖 {msg["text"]}</div>', unsafe_allow_html=True)
            if msg.get("meta"):
                st.markdown(f'<div class="bot-meta">{msg["meta"]}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Input — st.form enables Enter key ────────────────────
    with st.form(key="chat_form", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])
        with col1:
            user_input = st.text_input(
                "msg", label_visibility="collapsed",
                placeholder="Type your question and press Enter..."
            )
        with col2:
            submitted = st.form_submit_button("Send 📤")

    if submitted and user_input.strip():
        query = user_input.strip()
        st.session_state.messages.append({"role": "user", "text": query, "meta": None})
        result = chatbot.get_response(query)
        if result["found"]:
            meta = f"✅ {result['method']} | {result['confidence']}%"
            if result.get("matched_question"):
                meta += f" | Matched: \"{result['matched_question']}\""
        else:
            meta = "⚠️ Out of scope." if result["out_of_scope"] else "⚠️ No match found."
        st.session_state.messages.append({"role": "bot", "text": result["answer"], "meta": meta})
        st.rerun()

# ── Metrics Tab ───────────────────────────────────────────────
with tab2:
    st.markdown("### 📊 Model Evaluation Metrics")
    metrics = chatbot.metrics
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in zip([c1,c2,c3,c4],
        ["Accuracy","Precision","Recall","F1-Score"],
        [metrics["accuracy"],metrics["precision"],metrics["recall"],metrics["f1_score"]]):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{val}%</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)
    st.markdown("")
    st.markdown("### 📋 Classification Report")
    st.code(metrics["report"], language="text")
    st.markdown("### 🔧 Tech Stack")
    c1, c2 = st.columns(2)
    with c1:
        st.info("**Feature Extraction:** TF-IDF (unigrams + bigrams + trigrams)")
        st.info("**ML Model:** Logistic Regression")
        st.info("**Matching:** Cosine Similarity + Query Expansion")
    with c2:
        st.info("**Preprocessing:** Lowercasing, Regex, Stopword Removal")
        st.info("**Interface:** Streamlit")
        st.info("**Libraries:** scikit-learn, pandas, NumPy")

# ── About Tab ─────────────────────────────────────────────────
with tab3:
    st.markdown("""
### ℹ️ About This Project
**Project Title:** Intelligent FAQ Chatbot Using NLP and Machine Learning  
**Course:** Artificial Intelligence (CSC-350) – Sukkur IBA University

---
### 🔁 System Workflow
1. **User Input** → You type a question
2. **Preprocessing** → Lowercasing, punctuation removal, stopword removal
3. **Query Expansion** → Synonyms added ("teacher" → "professor instructor faculty")
4. **TF-IDF Vectorization** → Text converted to numerical features
5. **Cosine Similarity** → Finds most similar question in knowledge base
6. **Logistic Regression** → Intent classification as backup
7. **Out-of-scope Guard** → Rejects non-IBA questions politely

---
### 👥 Group Members
| Name | CMS ID |
|------|--------|
| Jeewan Gul | 023-23-0098 |
| Jameela | 053-23-0020 |
| Aisha Naz | 053-23-0002 |
""")
