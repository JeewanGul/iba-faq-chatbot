# Intelligent FAQ Chatbot
## CSC-350 Artificial Intelligence | Sukkur IBA University

**Group Members:**
- Jeewan Gul [023-23-0098]
- Jameela [053-23-0020]
- Aisha Naz [053-23-0002]

---

## 🚀 How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the app
```bash
streamlit run app.py
```

The chatbot will open in your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
faq_chatbot/
│
├── app.py              # Streamlit UI (main entry point)
├── chatbot_model.py    # NLP + ML engine (TF-IDF + Logistic Regression)
├── faq_data.py         # FAQ knowledge base (questions & answers)
├── requirements.txt    # Dependencies
└── README.md           # This file
```

---

## ⚙️ How It Works

1. **Data Collection** — FAQ dataset with university-related Q&A pairs
2. **Text Preprocessing** — Lowercasing, punctuation removal, stopword removal
3. **Feature Extraction** — TF-IDF Vectorization (unigrams + bigrams)
4. **Model** — Logistic Regression for intent classification
5. **Fallback** — Cosine Similarity when confidence is below threshold
6. **Evaluation** — Accuracy, Precision, Recall, F1-Score (train/test split)

---

## 📊 Evaluation Metrics

Metrics are displayed in the "Model Performance" tab of the app:
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-Score (weighted)
- Full Classification Report

---

## 💡 Sample Questions to Try

- What are the credit hours of the AI course?
- How can I apply for admission?
- What is the fee structure?
- When are the final exams?
- Are there any scholarships available?
- What is the grading system?
- Is hostel facility available?
- What topics are covered in AI?
