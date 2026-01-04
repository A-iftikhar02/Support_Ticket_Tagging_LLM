# 🎫 Auto-Tagging Support Tickets Using LLMs

## 📌 Project Overview
This project implements an **automatic support ticket tagging system** using:
- **Large Language Models (LLMs)** with **zero-shot** and **few-shot prompting**
- A **supervised machine learning baseline** for comparison
- An interactive **Streamlit GUI** for live demonstrations

Each support ticket is classified into **Top-3 most probable categories**, enabling faster routing and triage in customer support systems.

---

## 🎯 Objectives
- Automatically categorize free-text support tickets
- Compare **Zero-shot vs Few-shot LLM performance**
- Compare LLM methods against a **supervised baseline**
- Output **ranked Top-3 predictions**
- Demonstrate results via an interactive UI

---

## 📂 Dataset
- **Type:** Free-text support ticket dataset  
- **Size:** 4,000 tickets  
- **Labels:** 42 unique categories  
- **Ground Truth:** `tag_1` (primary category)

Example labels:
- Technical Support
- Urgent Issue
- Billing Issue
- Service Disruption
- IT Support

---

## 🧠 Methods Implemented

### 1️⃣ Zero-Shot LLM Classification
- Uses a Groq-hosted LLaMA model
- No labeled examples provided
- Relies purely on semantic understanding

**Strength:** Fast deployment  
**Limitation:** Lower accuracy on dataset-specific labels

---

### 2️⃣ Few-Shot LLM Classification
- Same LLM, but with **8 labeled examples** added to the prompt
- Improves alignment with dataset taxonomy

**Strength:** Better accuracy without training  
**Limitation:** Still weaker than supervised learning

---

### 3️⃣ Supervised Baseline (Fine-Tuned Comparison)
- **TF-IDF Vectorizer + Logistic Regression**
- Trained on 80% of the dataset
- Rare labels merged into an `"Other"` category for stability

**Strength:** Highest accuracy  
**Limitation:** Requires labeled data

---

## 📊 Evaluation Metrics
We evaluate using:
- **Top-1 Accuracy** → first predicted tag matches ground truth
- **Top-3 Accuracy (Hit@3)** → ground truth appears in top 3 predictions

---

## 📈 Results Summary

| Method | Description | Top-1 Accuracy | Top-3 Accuracy |
|------|------------|---------------|---------------|
| Zero-shot LLM | No examples | Lower | Moderate |
| Few-shot LLM | 8 labeled examples | ~30% | ~65–75% |
| Supervised Baseline | TF-IDF + LR | **~58%** | **~85%** |

**Key Insight:**  
> Few-shot prompting improves LLM performance, but supervised learning remains superior when labeled data is available.

---

## 🖥️ Streamlit GUI
An interactive **Streamlit app** allows users to:
- Enter or sample ticket text
- Choose prediction mode:
  - Baseline (offline)
  - Zero-shot LLM
  - Few-shot LLM
- View Top-3 predicted tags
- Instantly compare predictions with the true label

### Run the App
```bash
streamlit run app.py
