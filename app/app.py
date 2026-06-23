import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import streamlit as st
from utils import load_models, predict_article, explain_prediction
from generator import generate_fake_article

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

st.title("📰 Fake News Generator & Detector")
st.caption("Generative AI + NLP — WELFake Dataset · Logistic Regression / XGBoost")

try:
    tfidf, lr_model, xgb_model = load_models()
    models_ready = True
except FileNotFoundError as e:
    models_ready = False
    st.error(
        "Model files not found in `models/`. Run notebooks 02 and 03 first "
        "to generate `tfidf_vectorizer.pkl`, `logistic_regression.pkl`, "
        "and `xgboost_model.pkl`.\n\n" + str(e)
    )

if "history" not in st.session_state:
    st.session_state.history = []

tab1, tab2 = st.tabs(["🔍 Detector", "🤖 Generator (Red-Team)"])

with tab1:
    if not models_ready:
        st.stop()

    st.subheader("Paste an article to check")

    model_choice = st.radio(
        "Model", ["Logistic Regression", "XGBoost"], horizontal=True
    )

    title_input = st.text_input("Title", placeholder="Enter news headline...")
    text_input = st.text_area(
        "Article body", height=200, placeholder="Paste article text here..."
    )

    if st.button("🔍 Detect", type="primary", use_container_width=True):
        if not text_input.strip():
            st.warning("Please paste some article text.")
        else:
            label, confidence, clean_nostop, feats = predict_article(
                title_input, text_input, tfidf, lr_model, xgb_model, model_choice
            )

            if label == "FAKE":
                st.error(f"### 🚨 Verdict: FAKE  —  {confidence:.1f}% confidence")
            else:
                st.success(f"### ✅ Verdict: REAL  —  {confidence:.1f}% confidence")

            with st.expander("📊 Why this verdict? (top signal words)"):
                contributions = explain_prediction(clean_nostop, tfidf, lr_model, top_n=10)
                if contributions:
                    for word, weight in contributions:
                        direction = "🔴 → pushes FAKE" if weight > 0 else "🟢 → pushes REAL"
                        st.write(f"**{word}**&nbsp;&nbsp;`{weight:+.4f}`&nbsp;&nbsp;{direction}")
                else:
                    st.write("No strong signal words found (very short input).")

            with st.expander("🔬 Linguistic features detected"):
                st.json(feats)

            st.session_state.history.insert(0, {
                "title": title_input or "(no title)",
                "label": label,
                "confidence": round(confidence, 1),
            })

    if st.session_state.history:
        st.markdown("---")
        st.caption("Recent checks (this session)")
        for h in st.session_state.history[:5]:
            icon = "🚨" if h["label"] == "FAKE" else "✅"
            st.write(f"{icon} **{h['label']}** ({h['confidence']}%) — {h['title'][:80]}")

with tab2:
    st.subheader("Generate a synthetic fake article (adversarial testing)")
    st.caption(
        "⚠️ Generated content is fabricated on purpose and used only to "
        "stress-test the detector above — it's never published as real news."
    )

    topic = st.text_input(
        "Topic", placeholder="e.g. a new vaccine side effect, a tech company scandal..."
    )
    style = st.selectbox("Style", ["Tabloid", "Partisan blog", "Clickbait", "Satirical"])

    if st.button("✨ Generate", use_container_width=True):
        if not topic.strip():
            st.warning("Enter a topic first.")
        elif not models_ready:
            st.error("Detector models aren't loaded — generation works, but auto-scoring won't.")
        else:
            with st.spinner("Generating with HuggingFace (Gemma)..."):
                try:
                    article = generate_fake_article(topic, style.lower())
                except Exception as e:
                    st.error(f"Generation failed: {e}\n\nCheck that HF_TOKEN is set in `.env`.")
                    article = None

            if article:
                st.text_area("Generated Article", article, height=220)

                lines = [l for l in article.split("\n") if l.strip()]
                gen_title = lines[0] if lines else topic
                gen_body = "\n".join(lines[1:]) if len(lines) > 1 else article

                with st.spinner("Running it through the detector..."):
                    label, confidence, _, _ = predict_article(
                        gen_title, gen_body, tfidf, lr_model, xgb_model, "Logistic Regression"
                    )

                if label == "FAKE":
                    st.info(f"✅ Detector correctly flagged this as **FAKE** ({confidence:.1f}% confidence)")
                else:
                    st.warning(
                        f"⚠️ Detector was fooled — predicted **REAL** ({confidence:.1f}% confidence). "
                        "High-quality adversarial sample — worth adding to training data."
                    )
