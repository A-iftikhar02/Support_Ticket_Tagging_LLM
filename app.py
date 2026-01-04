import os
import json
import re
import time
import random
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Optional: Groq for LLM modes
try:
    from groq import Groq
except Exception:
    Groq = None

DATA_PATH = "data/tickets_clean.csv"
MODEL_PATH = "models/baseline_tfidf_lr.joblib"

st.set_page_config(page_title="Support Ticket Auto-Tagging", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    tags = sorted(df["label"].astype(str).unique().tolist())
    return df, tags

@st.cache_resource
def load_baseline():
    if not os.path.exists(MODEL_PATH):
        return None
    obj = joblib.load(MODEL_PATH)
    return obj["model"], obj["classes"]

def extract_json_object(text: str) -> dict:
    try:
        return json.loads(text)
    except:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError("No JSON found in model output.")
        return json.loads(m.group(0))

def zero_shot_prompt(ticket_text: str, tags: list[str]) -> str:
    tag_block = "\n".join([f"- {t}" for t in tags])
    return f"""
Classify the support ticket into the TOP 3 categories.

Allowed categories:
{tag_block}

Ticket:
\"\"\"{ticket_text[:2000]}\"\"\"

Return ONLY valid JSON:
{{"top_3_tags":["tag1","tag2","tag3"]}}
""".strip()

def few_shot_prompt(ticket_text: str, tags: list[str], examples: list[tuple[str,str]]) -> str:
    tag_block = "\n".join([f"- {t}" for t in tags])
    ex_block = "\n\n".join([f"Ticket: {t}\nLabel: {lab}" for t, lab in examples])
    return f"""
You are a support ticket classification system.

Here are some labeled examples:
{ex_block}

Allowed categories:
{tag_block}

Now classify this ticket.

Ticket:
\"\"\"{ticket_text[:2000]}\"\"\"

Return ONLY valid JSON:
{{"top_3_tags":["tag1","tag2","tag3"]}}
""".strip()

def groq_top3(prompt: str, tags: list[str], model_name="llama-3.1-8b-instant", max_retries=5) -> list[str]:
    if Groq is None:
        raise RuntimeError("groq package not installed. Run: pip install groq")
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set in environment variables.")

    client = Groq()
    last_err = None

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            raw = completion.choices[0].message.content
            data = extract_json_object(raw)
            top3 = data.get("top_3_tags")

            if not isinstance(top3, list) or len(top3) != 3:
                raise ValueError(f"Invalid top_3_tags: {top3}")

            top3 = [str(t).strip() for t in top3]
            invalid = [t for t in top3 if t not in tags]
            if invalid:
                raise ValueError(f"Invalid tags: {invalid}")

            return top3

        except Exception as e:
            last_err = e
            time.sleep(min(10, (2 ** attempt) + random.random()))

    raise RuntimeError(f"Groq call failed. Last error: {type(last_err).__name__}: {last_err}")

def baseline_top3(model, classes, text: str) -> list[str]:
    proba = model.predict_proba([text])[0]
    idx = np.argsort(proba)[-3:][::-1]
    return [classes[i] for i in idx]

# ---------------- UI ----------------
df, TAGS = load_data()
baseline = load_baseline()

st.title("🧾 Support Ticket Auto-Tagging (Top-3 Tags)")
st.caption("Modes: Baseline (offline) • Zero-shot LLM (Groq) • Few-shot LLM (Groq)")

col1, col2 = st.columns([2, 1], gap="large")

with col2:
    st.subheader("Settings")
    mode = st.radio(
        "Prediction mode",
        ["Baseline (TF-IDF + LR)", "LLM Zero-shot (Groq)", "LLM Few-shot (Groq)"],
        index=0
    )

    model_name = st.selectbox(
        "Groq model (LLM modes)",
        ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
        index=0
    )

    show_tags = st.checkbox("Show tag list", value=False)
    if show_tags:
        st.write(TAGS)

    st.markdown("---")
    st.subheader("Dataset info")
    st.write(f"Rows: {len(df)}")
    st.write(f"Unique labels: {len(TAGS)}")

with col1:
    st.subheader("Ticket input")
    sample_pick = st.checkbox("Use a random sample from dataset", value=True)

    if sample_pick:
        i = st.slider("Sample index", 0, min(200, len(df)-1), 0)
        ticket_text = st.text_area("Ticket text", value=str(df.loc[i, "text"]), height=220)
        true_label = str(df.loc[i, "label"])
        st.write(f"**True label (tag_1):** {true_label}")
    else:
        ticket_text = st.text_area("Ticket text", value="", height=220)
        true_label = None

    run = st.button("Predict Top-3 Tags", type="primary")

    if run:
        if not ticket_text.strip():
            st.error("Please enter ticket text.")
            st.stop()

        with st.spinner("Predicting..."):
            try:
                if mode == "Baseline (TF-IDF + LR)":
                    if baseline is None:
                        st.error("Baseline model not found. Run: python src/train_and_save_baseline.py")
                        st.stop()
                    model, classes = baseline
                    top3 = baseline_top3(model, classes, ticket_text)

                elif mode == "LLM Zero-shot (Groq)":
                    prompt = zero_shot_prompt(ticket_text, TAGS)
                    top3 = groq_top3(prompt, TAGS, model_name=model_name)

                else:  # Few-shot
                    few_shot_examples = [
                        ("My internet connection is down since morning", "Technical Support"),
                        ("I was charged twice for my monthly subscription", "Billing Issue"),
                        ("Cannot login to my account after password reset", "Login Issue"),
                        ("The system crashes whenever I upload a file", "Software Bug"),
                        ("Need help configuring my new router", "Product Support"),
                        ("Requesting a refund for my last order", "Refund Request"),
                        ("Service is unavailable in my area right now", "Service Outage"),
                        ("I want to upgrade my current plan", "Sales Inquiry"),
                    ]
                    prompt = few_shot_prompt(ticket_text, TAGS, few_shot_examples)
                    top3 = groq_top3(prompt, TAGS, model_name=model_name)

                st.success("Prediction complete ✅")
                st.write("### Top-3 Predicted Tags")
                st.write(f"1) **{top3[0]}**")
                st.write(f"2) **{top3[1]}**")
                st.write(f"3) **{top3[2]}**")

                if true_label is not None:
                    hit1 = (top3[0] == true_label)
                    hit3 = (true_label in top3)
                    st.write("### Quick check vs True Label")
                    st.write(f"Top-1 correct: **{hit1}**")
                    st.write(f"Top-3 hit: **{hit3}**")

            except Exception as e:
                st.error(str(e))
