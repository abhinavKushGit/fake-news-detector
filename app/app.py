import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import streamlit as st
from utils import (
    load_models,
    load_bert,
    predict_article,
    predict_article_bert,
    explain_prediction
)
from generator import generate_fake_article

st.set_page_config(
    page_title="NLP Fake News Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Tighten sidebar padding */
section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }

/* Verdict block */
.verdict-box {
    border-radius: 6px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}
.verdict-fake { background: #fff1f0; border-left: 5px solid #cf1322; color: #cf1322; }
.verdict-real { background: #f0fff4; border-left: 5px solid #237804; color: #237804; }

/* Contribution bars */
.contrib-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.25rem 0;
    font-family: monospace;
    font-size: 0.85rem;
    border-bottom: 1px solid #f0f0f0;
}
.contrib-word { width: 140px; font-weight: 600; color: #333; }
.contrib-bar-wrap { flex: 1; height: 10px; background: #f0f0f0; border-radius: 4px; overflow: hidden; }
.bar-fake  { height: 100%; background: #cf1322; border-radius: 4px; }
.bar-real  { height: 100%; background: #237804; border-radius: 4px; }
.contrib-score { width: 70px; text-align: right; color: #888; }

/* History entries */
.hist-entry {
    padding: 0.35rem 0;
    border-bottom: 1px solid #eee;
    font-size: 0.82rem;
    display: flex;
    gap: 0.4rem;
    align-items: baseline;
}
.hist-badge-fake { color: #cf1322; font-weight: 700; }
.hist-badge-real { color: #237804; font-weight: 700; }

/* Section label */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 0.4rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading models…")
def get_models():
    tfidf, lr, xgb = load_models()
    try:
        tok, mdl, dev = load_bert()
    except Exception:
        tok, mdl, dev = None, None, None
    return tfidf, lr, xgb, tok, mdl, dev

try:
    tfidf, lr_model, xgb_model, bert_tok, bert_mdl, bert_dev = get_models()
    models_ready = True
    bert_ready   = bert_mdl is not None
except FileNotFoundError as e:
    models_ready = False
    bert_ready   = False
    st.error(f"Model files missing — run notebooks 02 & 03 first.\n\n`{e}`")
    st.stop()

if "history"  not in st.session_state: st.session_state.history  = []
if "mode"     not in st.session_state: st.session_state.mode     = "Detect"
if "result"   not in st.session_state: st.session_state.result   = None
if "gen_out"  not in st.session_state: st.session_state.gen_out  = None


with st.sidebar:
    st.markdown("### GEN-AI Project: Fake News Lab")
    st.caption("WELFake · 72K articles · LR / XGBoost / BERT")
    st.divider()

    mode = st.radio("Mode", ["Detect", "Generate"], horizontal=True, label_visibility="collapsed")
    st.session_state.mode = mode
    st.divider()

    if mode == "Detect":
        st.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
        model_opts = ["Logistic Regression", "XGBoost"]
        if bert_ready:
            model_opts.append("BERT")
        else:
            st.caption("_BERT not loaded — run notebook 04 first_")

        model_choice = st.selectbox("Model", model_opts, label_visibility="collapsed")

        st.markdown('<div class="section-label">Article</div>', unsafe_allow_html=True)
        title_input = st.text_input("Headline", placeholder="Paste headline…", label_visibility="collapsed")
        text_input  = st.text_area("Body", height=220, placeholder="Paste article body…", label_visibility="collapsed")

        word_count = len(text_input.split()) if text_input else 0
        st.caption(f"{word_count} words")
        if 0 < word_count < 50:
            st.warning("Short input — confidence may be unreliable under 50 words.")

        run_detect = st.button("Run detection →", type="primary", use_container_width=True)

    else:
        st.markdown('<div class="section-label">Generator</div>', unsafe_allow_html=True)
        topic = st.text_input("Topic", placeholder="e.g. vaccine side effect…", label_visibility="collapsed")
        style = st.selectbox("Style", ["Tabloid", "Partisan blog", "Clickbait", "Satirical"],
                             label_visibility="collapsed")
        st.caption("Uses HuggingFace Gemma · requires `HF_TOKEN` in `.env`")
        run_gen = st.button("Generate article →", type="primary", use_container_width=True)

    if st.session_state.history:
        st.divider()
        st.markdown('<div class="section-label">History</div>', unsafe_allow_html=True)
        for h in st.session_state.history[:6]:
            badge_class = "hist-badge-fake" if h["label"] == "FAKE" else "hist-badge-real"
            st.markdown(
                f'<div class="hist-entry">'
                f'<span class="{badge_class}">{h["label"]}</span>'
                f'<span style="color:#888">{h["conf"]}%</span>'
                f'<span style="color:#555;flex:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">'
                f'{h["title"][:45]}</span>'
                f'</div>',
                unsafe_allow_html=True
            )


if st.session_state.mode == "Detect":

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="section-label">Verdict</div>', unsafe_allow_html=True)

        if "run_detect" in dir() and run_detect:
            if not text_input.strip():
                st.warning("Paste some article text first.")
            else:
                with st.spinner("Analysing…"):
                    if model_choice == "BERT":
                        label, confidence = predict_article_bert(
                            title_input, text_input,
                            bert_tok, bert_mdl, bert_dev
                        )
                        clean_nostop, feats, contribs = "", {}, []
                    else:
                        label, confidence, clean_nostop, feats = predict_article(
                            title_input, text_input,
                            tfidf, lr_model, xgb_model, model_choice
                        )
                        contribs = explain_prediction(clean_nostop, tfidf, lr_model, top_n=10)

                st.session_state.result = {
                    "label": label, "confidence": confidence,
                    "contribs": contribs, "feats": feats,
                    "model": model_choice, "title": title_input
                }
                st.session_state.history.insert(0, {
                    "title": title_input or "(no title)",
                    "label": label,
                    "conf": round(confidence, 1)
                })

        r = st.session_state.result
        if r:
            box_class = "verdict-fake" if r["label"] == "FAKE" else "verdict-real"
            icon      = "🚨" if r["label"] == "FAKE" else "✅"
            st.markdown(
                f'<div class="verdict-box {box_class}">'
                f'{icon} &nbsp; {r["label"]} &nbsp;·&nbsp; {r["confidence"]:.1f}% confidence'
                f'<br><small style="font-weight:400;opacity:0.75">via {r["model"]}</small>'
                f'</div>',
                unsafe_allow_html=True
            )

            if r["contribs"]:
                st.markdown('<div class="section-label">Signal words</div>', unsafe_allow_html=True)
                max_abs = max(abs(w) for _, w in r["contribs"]) or 1
                for word, weight in r["contribs"]:
                    is_fake  = weight > 0
                    pct      = int(abs(weight) / max_abs * 100)
                    bar_cls  = "bar-fake" if is_fake else "bar-real"
                    arrow    = "→ FAKE" if is_fake else "→ REAL"
                    st.markdown(
                        f'<div class="contrib-row">'
                        f'<span class="contrib-word">{word}</span>'
                        f'<div class="contrib-bar-wrap"><div class="{bar_cls}" style="width:{pct}%"></div></div>'
                        f'<span class="contrib-score">{weight:+.3f}</span>'
                        f'<span style="font-size:0.75rem;color:#aaa;width:70px">{arrow}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
        else:
            st.markdown(
                '<div style="color:#bbb;padding:3rem 0;text-align:center;font-size:0.95rem">'
                'Verdict appears here after running detection.'
                '</div>',
                unsafe_allow_html=True
            )

    with right:
        st.markdown('<div class="section-label">Linguistic profile</div>', unsafe_allow_html=True)

        r = st.session_state.result
        if r and r.get("feats"):
            feats = r["feats"]

            rows = [
                ("Title length",      f'{feats["title_len"]} words'),
                ("Body length",       f'{feats["text_len"]} words'),
                ("UPPERCASE ratio",   f'{feats["uppercase_ratio"]:.3f}'),
                ("Exclamation marks", str(feats["exclamation_count"])),
                ("Question marks",    str(feats["question_count"])),
                ("ALL-CAPS words",    str(feats["caps_words"])),
                ("Reuters byline",    "Yes ✓" if feats["has_reuters"] else "No"),
            ]
            for label_txt, val in rows:
                c1, c2 = st.columns([2, 1])
                c1.markdown(f'<span style="font-size:0.85rem;color:#555">{label_txt}</span>',
                            unsafe_allow_html=True)
                c2.markdown(f'<span style="font-size:0.85rem;font-weight:600">{val}</span>',
                            unsafe_allow_html=True)
            st.divider()

            st.caption(
                "High UPPERCASE ratio, many exclamations, and no Reuters byline "
                "are common markers of fabricated articles in the WELFake dataset."
            )
        elif r and r["model"] == "BERT":
            st.info("Linguistic features are only computed for LR / XGBoost mode.")
        else:
            st.markdown(
                '<div style="color:#bbb;padding:3rem 0;text-align:center;font-size:0.95rem">'
                'Features appear here after running detection.'
                '</div>',
                unsafe_allow_html=True
            )


else:
    st.markdown(
        "**Adversarial testing** — generates a fabricated article, "
        "then immediately runs it through the detector to see if it's caught."
    )
    st.caption("⚠️ All generated content is synthetic and for research use only.")
    st.divider()

    if "run_gen" in dir() and run_gen:
        if not topic.strip():
            st.warning("Enter a topic in the sidebar first.")
        else:
            with st.spinner("Generating…"):
                try:
                    article = generate_fake_article(topic, style.lower())
                    st.session_state.gen_out = {"article": article, "scored": False,
                                                "label": None, "conf": None}
                except Exception as e:
                    st.error(f"Generation failed: {e}\n\nCheck `HF_TOKEN` in `.env`.")

            if st.session_state.gen_out:
                lines     = [l for l in st.session_state.gen_out["article"].split("\n") if l.strip()]
                gen_title = lines[0] if lines else topic
                gen_body  = "\n".join(lines[1:]) if len(lines) > 1 else st.session_state.gen_out["article"]

                with st.spinner("Running through detector…"):
                    lbl, conf, _, _ = predict_article(
                        gen_title, gen_body, tfidf, lr_model, xgb_model, "Logistic Regression"
                    )
                st.session_state.gen_out.update({"scored": True, "label": lbl, "conf": conf})
                st.session_state.history.insert(0, {
                    "title": gen_title, "label": lbl, "conf": round(conf, 1)
                })

    g = st.session_state.gen_out
    if g:
        col_a, col_b = st.columns([3, 1], gap="large")

        with col_a:
            st.markdown('<div class="section-label">Generated article</div>', unsafe_allow_html=True)
            st.text_area("", g["article"], height=280, label_visibility="collapsed")

        with col_b:
            st.markdown('<div class="section-label">Detector result</div>', unsafe_allow_html=True)
            if g["scored"]:
                if g["label"] == "FAKE":
                    st.markdown(
                        f'<div class="verdict-box verdict-fake">'
                        f'🚨 FAKE<br><small style="font-weight:400">{g["conf"]:.1f}% confidence</small>'
                        f'<br><small style="font-weight:400;opacity:0.75">Detector caught it ✓</small>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="verdict-box verdict-real">'
                        f'⚠️ REAL<br><small style="font-weight:400">{g["conf"]:.1f}% confidence</small>'
                        f'<br><small style="font-weight:400;opacity:0.75">Detector was fooled</small>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                    st.caption("High-quality adversarial sample — consider adding to training data.")
    else:
        st.markdown(
            '<div style="color:#bbb;padding:4rem 0;text-align:center;font-size:0.95rem">'
            'Generated article appears here.'
            '</div>',
            unsafe_allow_html=True
        )