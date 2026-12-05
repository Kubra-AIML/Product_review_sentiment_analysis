import csv
import html
import unicodedata
from collections import Counter

import matplotlib.pyplot as plt
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
)
from src.predict import load_model


COLORS = {
    "negative": "#C95C45",
    "neutral": "#D6A53D",
    "positive": "#3F8271",
    "ink": "#1F3435",
    "muted": "#71817E",
    "line": "#DCE4DE",
}

st.set_page_config(
    page_title="Review Signal | Sentiment Studio",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');
    :root {
        --ink:#1f3435; --muted:#71817e; --line:#dce4de; --paper:#f5f7f2;
        --white:#fff; --coral:#c95c45; --gold:#d6a53d; --green:#3f8271;
    }
    html, body, [class*="css"] { font-family:'DM Sans','Segoe UI',sans-serif; color:var(--ink); }
    .stApp { background:var(--paper); }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:1.25rem; padding-bottom:3rem; }
    h1,h2,h3 { color:var(--ink); }
    h1 { font-family:'Newsreader',Georgia,serif; font-size:2.55rem; font-weight:500; line-height:1.08; margin-bottom:.35rem; }
    h2 { font-size:1.22rem; font-weight:650; }
    h3 { font-size:1rem; font-weight:650; }
    .hero-shell { background:#fff; color:var(--ink); margin:-1.25rem -1rem 2rem; padding:1.05rem clamp(1.25rem, 5vw, 4.5rem) 3rem; border-bottom:1px solid var(--line); }
    .hero-nav { display:flex; align-items:center; justify-content:space-between; min-height:2.7rem; padding-bottom:.9rem; border-bottom:1px solid var(--line); }
    .hero-brand { color:var(--ink); font-size:1.08rem; font-weight:700; }
    .hero-brand-accent { color:var(--green); }
    .hero-status { display:flex; align-items:center; gap:.55rem; color:var(--green); font-family:'DM Mono',monospace; font-size:.69rem; letter-spacing:.08em; }
    .hero-status-dot { width:7px; height:7px; border-radius:50%; background:var(--green); }
    .hero-message { max-width:850px; margin:3.2rem auto 0; text-align:center; }
    .hero-kicker { color:var(--green); font-family:'DM Mono',monospace; font-size:.72rem; letter-spacing:.22em; text-transform:uppercase; }
    .hero-heading { margin:1.15rem 0 .85rem; color:var(--ink); font-family:'DM Sans','Segoe UI',sans-serif; font-size:3.25rem; font-weight:700; line-height:1.12; }
    .hero-heading-accent { color:var(--green); }
    .hero-description { max-width:690px; margin:0 auto; color:var(--muted); font-size:1.05rem; line-height:1.6; }
    .section-kicker { color:var(--muted); font-family:'DM Mono',monospace; font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; }
    .panel { background:var(--white); border:1px solid var(--line); border-radius:8px; padding:1.1rem 1.15rem; }
    .result-label { font-family:'Newsreader',Georgia,serif; font-size:2rem; line-height:1.05; text-transform:capitalize; color:var(--ink); margin:.15rem 0 .45rem; }
    .result-label.negative { color:var(--coral); }
    .result-label.neutral { color:#9a6e10; }
    .result-label.positive { color:var(--green); }
    .prob-row { display:flex; align-items:center; justify-content:space-between; margin:.45rem 0 .1rem; }
    .prob-name { text-transform:capitalize; font-size:.84rem; }
    .prob-number { font-family:'DM Mono',monospace; font-size:.75rem; color:var(--muted); }
    .prob-track { height:6px; overflow:hidden; border-radius:99px; background:#e8ede8; margin-bottom:.55rem; }
    .prob-fill { height:100%; border-radius:99px; }
    .prob-fill.positive { background:var(--green); }
    .prob-fill.neutral { background:var(--gold); }
    .prob-fill.negative { background:var(--coral); }
    .term-list { display:flex; flex-wrap:wrap; gap:.42rem; margin:.65rem 0; }
    .term-chip { display:inline-block; padding:.28rem .52rem; border-radius:4px; font-family:'DM Mono',monospace; font-size:.72rem; border:1px solid var(--line); color:var(--ink); background:#f7f9f5; }
    .term-chip.used { border-color:#a9c5ba; background:#edf5f0; }
    .term-chip.oov { color:#929d99; background:#f5f6f3; text-decoration:line-through; }
    .evidence-line { display:flex; justify-content:space-between; gap:1rem; padding:.38rem 0; border-bottom:1px solid #edf0ec; font-size:.82rem; }
    .evidence-line:last-child { border-bottom:0; }
    .evidence-value { font-family:'DM Mono',monospace; font-size:.72rem; white-space:nowrap; }
    .step-number { color:var(--coral); font-family:'DM Mono',monospace; font-size:.72rem; }
    .step-title { color:var(--ink); font-weight:650; margin:.16rem 0; }
    .step-copy { color:var(--muted); font-size:.84rem; line-height:1.5; }
    .note-box { border-left:3px solid var(--gold); padding:.65rem .85rem; background:#fbf8ee; color:#665834; font-size:.82rem; line-height:1.5; }
    .stTabs [data-baseweb="tab-list"] { gap:1.4rem; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { height:2.8rem; padding:0 .1rem; color:var(--muted); }
    .stTabs [aria-selected="true"] { color:var(--ink) !important; border-bottom-color:var(--coral) !important; }
    .stButton > button[kind="primary"] { background:var(--ink); border-color:var(--ink); }
    .stButton > button { border-radius:6px; }
    div[data-testid="stTextArea"] textarea { border-radius:6px; background:#fff; }
    div[data-testid="stMetric"] { background:transparent; padding:.2rem 0; }
    div[data-testid="stMetricValue"] { color:var(--ink); }
    @media (max-width:640px) {
        .hero-shell { margin:-1.25rem -.5rem 1.5rem; padding:1rem 1.15rem 2rem; }
        .hero-nav { align-items:flex-start; gap:.8rem; }
        .hero-brand { font-size:.95rem; }
        .hero-status { font-size:.58rem; text-align:right; }
        .hero-message { margin-top:2.5rem; }
        .hero-heading { font-size:2.55rem; }
        .hero-description { font-size:.95rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_tfidf_transformer():
    vectorizer = get_model().named_steps["tfidf"]
    transformer = TfidfTransformer(
        norm=vectorizer.norm,
        use_idf=vectorizer.use_idf,
        smooth_idf=vectorizer.smooth_idf,
        sublinear_tf=vectorizer.sublinear_tf,
    )
    transformer.idf_ = vectorizer.idf_
    return transformer


@st.cache_data(show_spinner="Reading the review collection...")
def load_dataset_stats(path_string):
    sentiment_counts = Counter()
    rating_counts = Counter()
    products = {}
    total_reviews = 0

    with open(path_string, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            sentiment = row.get("sentiment", "").strip().lower()
            product = row.get("product_name", "").strip() or "Unspecified product"
            text = row.get("text", "").strip()
            try:
                rating = float(row.get("rating", ""))
            except (TypeError, ValueError):
                rating = 0.0
            if not sentiment or not text:
                continue

            total_reviews += 1
            sentiment_counts[sentiment] += 1
            if rating:
                rating_counts[rating] += 1
            stats = products.setdefault(
                product,
                {"count": 0, "ratings": 0.0, "sentiments": Counter(), "samples": []},
            )
            stats["count"] += 1
            stats["ratings"] += rating
            stats["sentiments"][sentiment] += 1
            if len(stats["samples"]) < 3:
                stats["samples"].append({"text": text, "sentiment": sentiment})

    return total_reviews, sentiment_counts, rating_counts, products


def analyze_review(text, model, tfidf_transformer):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    clean_text = text.strip()
    classes = [str(label) for label in classifier.classes_]
    analyzed_terms = vectorizer.build_analyzer()(clean_text)
    term_counts = Counter(analyzed_terms)
    active_terms = [
        (term, count)
        for term, count in term_counts.items()
        if term in vectorizer.vocabulary_
    ]
    feature_columns = [vectorizer.vocabulary_[term] for term, _ in active_terms]
    feature_counts = [count for _, count in active_terms]
    count_matrix = csr_matrix(
        (feature_counts, ([0] * len(feature_columns), feature_columns)),
        shape=(1, len(vectorizer.vocabulary_)),
        dtype=vectorizer.dtype,
    )
    feature_vector = tfidf_transformer.transform(count_matrix)
    class_index = int(classifier.decision_function(feature_vector).argmax())
    predicted = str(classifier.classes_[class_index])
    probabilities = classifier.predict_proba(feature_vector)[0]
    scores = {label: float(score) for label, score in zip(classes, probabilities)}

    unique_terms = list(dict.fromkeys(analyzed_terms))
    known_terms = {term for term in unique_terms if term in vectorizer.vocabulary_}
    weighted_features = feature_vector.multiply(classifier.coef_[class_index]).tocoo()
    feature_names = vectorizer.get_feature_names_out()
    contributions = [
        (str(feature_names[index]), float(value))
        for index, value in zip(weighted_features.col, weighted_features.data)
    ]
    supporting = sorted(
        (item for item in contributions if item[1] > 0),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    opposing = sorted(
        (item for item in contributions if item[1] < 0),
        key=lambda item: item[1],
    )[:5]

    return {
        "sentiment": predicted,
        "probabilities": scores,
        "word_tokens": [term for term in unique_terms if " " not in term],
        "bigram_features": [term for term in unique_terms if " " in term],
        "known_terms": known_terms,
        "supporting": supporting,
        "opposing": opposing,
    }


def render_probability_rows(scores):
    for label in ("positive", "neutral", "negative"):
        score = scores.get(label, 0.0)
        st.markdown(
            f'<div class="prob-row"><span class="prob-name">{label}</span>'
            f'<span class="prob-number">{score:.1%}</span></div>'
            f'<div class="prob-track"><div class="prob-fill {label}" style="width:{score:.1%}"></div></div>',
            unsafe_allow_html=True,
        )


def render_evidence(items, empty_message):
    if not items:
        st.caption(empty_message)
        return
    for term, value in items:
        st.markdown(
            f'<div class="evidence-line"><span>{html.escape(term)}</span>'
            f'<span class="evidence-value">{value:+.4f}</span></div>',
            unsafe_allow_html=True,
        )


def display_product_name(name, limit=96):
    cleaned = "".join(
        " " if unicodedata.category(character) in {"Cc", "Cs"} else character
        for character in name
    )
    cleaned = " ".join(cleaned.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def draw_bars(labels, values, colors, title, horizontal=False):
    figure, axis = plt.subplots(figsize=(8, 3.5 if not horizontal else 4.1))
    figure.patch.set_facecolor("white")
    axis.set_facecolor("white")
    if horizontal:
        bars = axis.barh(range(len(labels)), values, color=colors, height=0.62)
        axis.set_yticks(range(len(labels)), labels=labels)
        axis.invert_yaxis()
        axis.tick_params(axis="y", length=0, colors=COLORS["muted"], labelsize=8)
        axis.tick_params(axis="x", length=0, labelbottom=False)
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_color(COLORS["line"])
    else:
        bars = axis.bar(labels, values, color=colors, width=0.56)
        axis.tick_params(axis="x", colors=COLORS["muted"], length=0, pad=8)
        axis.tick_params(axis="y", left=False, labelleft=False)
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_color(COLORS["line"])
    axis.set_title(title, loc="left", color=COLORS["ink"], fontsize=12, pad=15)
    axis.grid(axis="x" if horizontal else "y", color="#E9EEEA", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for bar, value in zip(bars, values):
        if horizontal:
            axis.text(value, bar.get_y() + bar.get_height() / 2, f" {value:,}", va="center", fontsize=8, color=COLORS["ink"])
        else:
            axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=9, color=COLORS["ink"])
    figure.tight_layout()
    st.pyplot(figure, width="stretch", alt=f"{title} across the selected review data.")
    plt.close(figure)


def render_model_explanation(result, vectorizer):
    st.markdown("#### 01 / Tokenization")
    st.write(
        "The fitted vectorizer lowercases the review, strips accents, and splits it into word tokens once."
    )
    known_terms = result["known_terms"]
    word_tokens = result["word_tokens"]
    if word_tokens:
        chips = "".join(
            f'<span class="term-chip {"used" if term in known_terms else "oov"}">{html.escape(term)}</span>'
            for term in word_tokens[:48]
        )
        st.caption("WORD TOKENS")
        st.markdown(f'<div class="term-list">{chips}</div>', unsafe_allow_html=True)
        bigrams = result["bigram_features"]
        if bigrams:
            bigram_chips = "".join(
                f'<span class="term-chip {"used" if term in known_terms else "oov"}">{html.escape(term)}</span>'
                for term in bigrams[:48]
            )
            st.caption("DERIVED TWO-WORD FEATURES")
            st.markdown(f'<div class="term-list">{bigram_chips}</div>', unsafe_allow_html=True)
        st.caption(
            f"The adjacent pairs are extra TF-IDF features derived from these tokens, not a second tokenization pass. "
            f"{len(known_terms)} features are in the model's {len(vectorizer.vocabulary_):,}-term vocabulary; crossed-out terms are ignored."
        )
    else:
        st.info("No terms were produced by the model's analyzer.")

    st.markdown("#### 02 / TF-IDF weighting")
    st.write("Known terms become TF-IDF values: term frequency is balanced against how common each feature was in the training corpus.")
    st.markdown("#### 03 / Logistic Regression evidence")
    st.write("The classifier combines weighted features into a score for each class. Evidence below shows each feature's contribution to the predicted class score.")
    evidence_left, evidence_right = st.columns(2)
    with evidence_left:
        st.caption("PUSHING TOWARD PREDICTION")
        render_evidence(result["supporting"], "No in-vocabulary terms contributed positively.")
    with evidence_right:
        st.caption("PUSHING AGAINST PREDICTION")
        render_evidence(result["opposing"], "No in-vocabulary terms contributed negatively.")

    st.markdown("#### 04 / Class probabilities")
    st.write("Softmax converts the three class scores into probabilities. The highest-probability class is the final prediction.")
    render_probability_rows(result["probabilities"])
    st.caption("Feature contributions describe the fitted classifier, not a human explanation or a word-by-word sentiment dictionary.")


def main():
    st.markdown(
        '<section class="hero-shell"><div class="hero-nav">'
        '<div class="hero-brand">✦ SENTIMENT <span class="hero-brand-accent">X-RAY</span></div>'
        '<div class="hero-status"><span class="hero-status-dot"></span>AI ENGINE ACTIVE</div>'
        '</div><div class="hero-message">'
        '<div class="hero-kicker">ARTIFICIAL INTELLIGENCE · NLP</div>'
        '<h1 class="hero-heading">Understand the emotion<br><span class="hero-heading-accent">behind every word.</span></h1>'
        '<p class="hero-description">Explore how product reviews become positive, negative, or neutral predictions.</p>'
        '</div></section>',
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error("The trained model is missing. Run `python -m src.train` first.")
        st.stop()

    model = get_model()
    review_tab, dataset_tab, model_tab = st.tabs(["Review lab", "Dataset explorer", "How it works"])

    with review_tab:
        st.markdown('<div class="section-kicker">01 / Live analysis</div>', unsafe_allow_html=True)
        input_column, result_column = st.columns(
            [1.05, 0.95],
            gap="large",
            vertical_alignment="top",
        )
        with input_column.container(border=True, height="stretch"):
            st.subheader("Analyze a review")
            st.caption("Paste customer feedback. The trained model returns a class and probabilities.")
            examples = {
                "Positive example": "Excellent quality and fast delivery. It works perfectly.",
                "Neutral example": "The product arrived today. It is the size described.",
                "Negative example": "Stopped working after two days. Very disappointing.",
            }
            example_columns = st.columns(3)
            for column, (label, value) in zip(example_columns, examples.items()):
                with column:
                    if st.button(
                        label,
                        key=f"example_{label}",
                        width="stretch",
                        wrap=True,
                    ):
                        st.session_state["review_input"] = value
            with st.form("review_analysis"):
                review_text = st.text_area(
                    "Review sentence",
                    key="review_input",
                    height=170,
                    placeholder="Example: The sound is clear and the battery lasts all day...",
                    label_visibility="collapsed",
                )
                submitted = st.form_submit_button(
                    "Analyze review",
                    type="primary",
                    icon=":material/search:",
                    width="stretch",
                )
            if submitted:
                if not review_text.strip():
                    st.warning("Add a review before running the analysis.")
                else:
                    st.session_state["latest_analysis"] = {
                        "text": review_text.strip(),
                        "result": analyze_review(
                            review_text,
                            model,
                            get_tfidf_transformer(),
                        ),
                    }

        latest = st.session_state.get("latest_analysis")
        with result_column.container(border=True, height="stretch"):
            st.subheader("Sentiment result")
            if latest:
                result = latest["result"]
                sentiment = result["sentiment"]
                confidence = result["probabilities"].get(sentiment, 0.0)
                st.markdown(f'<div class="result-label {sentiment}">{sentiment}</div>', unsafe_allow_html=True)
                st.caption(f"Highest class probability · {confidence:.1%}")
                render_probability_rows(result["probabilities"])
            else:
                st.markdown('<div class="result-label">Awaiting review</div>', unsafe_allow_html=True)
                st.caption("Your prediction and class probabilities will appear here.")
                st.caption("TF-IDF + Logistic Regression · no VADER lexicon")

        if latest:
            with st.expander("See how the model analyzed this review", expanded=True):
                render_model_explanation(latest["result"], model.named_steps["tfidf"])

    with dataset_tab:
        st.markdown('<div class="section-kicker">02 / Review collection</div>', unsafe_allow_html=True)
        st.subheader("What customers are saying")
        if not PROCESSED_DATA_PATH.exists():
            st.warning("The processed review file was not found. Run the preprocessing script first.")
        else:
            total, sentiments, ratings, products = load_dataset_stats(str(PROCESSED_DATA_PATH))
            metric_columns = st.columns(4)
            metric_columns[0].metric("Reviews analyzed", f"{total:,}")
            for index, label in enumerate(("positive", "neutral", "negative"), start=1):
                share = sentiments.get(label, 0) / max(total, 1)
                metric_columns[index].metric(label.title(), f"{share:.1%}")

            chart_left, chart_right = st.columns(2, gap="large")
            with chart_left:
                draw_bars(
                    ["positive", "neutral", "negative"],
                    [sentiments.get(label, 0) for label in ("positive", "neutral", "negative")],
                    [COLORS[label] for label in ("positive", "neutral", "negative")],
                    "Review sentiment",
                )
            with chart_right:
                draw_bars(["1", "2", "3", "4", "5"], [ratings.get(float(value), 0) for value in range(1, 6)], ["#C95C45", "#D98955", "#D6A53D", "#82A58C", "#3F8271"], "Rating distribution")

            ranked_products = sorted(products, key=lambda name: products[name]["count"], reverse=True)
            top_products = ranked_products[:10]
            st.markdown("#### Most-reviewed products")
            labels = [display_product_name(name, 54) for name in top_products]
            draw_bars(
                labels,
                [products[name]["count"] for name in top_products],
                ["#4E8076"] * len(top_products),
                "Review volume",
                horizontal=True,
            )

            if ranked_products:
                st.markdown("#### Product profile")
                selected_product = st.selectbox(
                    "Choose a product",
                    ranked_products[:100],
                    format_func=display_product_name,
                )
                stats = products[selected_product]
                average_rating = stats["ratings"] / max(stats["count"], 1)
                profile_metrics = st.columns(2)
                profile_metrics[0].metric("Customer reviews", f"{stats['count']:,}")
                profile_metrics[1].metric("Average rating", f"{average_rating:.2f} / 5")
                draw_bars(
                    ["positive", "neutral", "negative"],
                    [stats["sentiments"].get(label, 0) for label in ("positive", "neutral", "negative")],
                    [COLORS[label] for label in ("positive", "neutral", "negative")],
                    "Sentiment mix for this product",
                )
                st.markdown("#### Sample reviews")
                for sample in stats["samples"]:
                    color = COLORS.get(sample["sentiment"], COLORS["muted"])
                    with st.container(border=True):
                        st.markdown(
                            f'<div class="evidence-line"><span>{html.escape(sample["text"][:300])}</span>'
                            f'<span class="evidence-value" style="color:{color}">{html.escape(sample["sentiment"])}</span></div>',
                            unsafe_allow_html=True,
                        )

    with model_tab:
        st.markdown('<div class="section-kicker">03 / Model card</div>', unsafe_allow_html=True)
        st.subheader("From review text to a class")
        st.markdown(
            '<div class="note-box">This is the actual inference path used by the saved model. '
            'The explanation reflects its learned vocabulary and coefficients, not a separate sentiment lexicon.</div>',
            unsafe_allow_html=True,
        )
        model_columns = st.columns(4, gap="medium")
        model_steps = [
            ("01", "Normalize & tokenize", "Lowercase text, strip accents, then emit unigrams and adjacent bigrams."),
            ("02", "Build TF-IDF vector", "Map known terms into the fitted vocabulary and weight them."),
            ("03", "Score three classes", "Logistic Regression scores negative, neutral and positive."),
            ("04", "Return probabilities", "Softmax converts the scores; the highest probability is selected."),
        ]
        for column, (number, title, copy) in zip(model_columns, model_steps):
            with column:
                st.markdown(
                    f'<div class="panel"><div class="step-number">STEP {number}</div>'
                    f'<div class="step-title">{title}</div><div class="step-copy">{copy}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown(" ")
        report_column, matrix_column = st.columns([0.85, 1.15], gap="large")
        with report_column:
            st.markdown("#### Evaluation snapshot")
            if CLASSIFICATION_REPORT_PATH.exists():
                st.code(CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"), language="text")
        with matrix_column:
            st.markdown("#### Confusion matrix")
            if CONFUSION_MATRIX_PATH.exists():
                st.image(
                    str(CONFUSION_MATRIX_PATH),
                    width="stretch",
                    alt="Held-out predictions compared with true sentiment labels.",
                )
        st.caption("Training labels: 1–2 stars = negative, 3 stars = neutral, and 4–5 stars = positive.")

    st.markdown(
        '<div style="border-top:1px solid #dce4de;margin-top:2rem;padding-top:.8rem;'
        'display:flex;justify-content:space-between;color:#71817e;font-family:DM Mono,monospace;'
        'font-size:.65rem"><span>REVIEW SIGNAL &nbsp; / &nbsp; PRODUCT REVIEW SENTIMENT ANALYSIS</span>'
        '<span>TF-IDF · LOGISTIC REGRESSION</span></div>',
        unsafe_allow_html=True,
    )


main()