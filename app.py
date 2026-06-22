"""
EntityRadar — Named Entity Recognition Tool
Streamlit app: paste text → color-coded entity highlights + export
Run:
  pip install -r requirements.txt
  python -m spacy download en_core_web_sm
  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import re
import io

# Try spaCy; fall back to a rule-based mini NER if not installed
SPACY_AVAILABLE = False
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    pass

st.set_page_config(page_title="EntityRadar", page_icon="🔍", layout="wide")

# ── Load spaCy model ──────────────────────────────────────────────────────────
@st.cache_resource
def load_nlp():
    if not SPACY_AVAILABLE:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        try:
            spacy.cli.download("en_core_web_sm")
            return spacy.load("en_core_web_sm")
        except Exception:
            return None

nlp = load_nlp()

# ── Color map for entity types ────────────────────────────────────────────────
ENTITY_COLORS = {
    "PERSON":   "#3498db",
    "ORG":      "#e74c3c",
    "GPE":      "#2ecc71",
    "LOC":      "#27ae60",
    "DATE":     "#9b59b6",
    "TIME":     "#8e44ad",
    "MONEY":    "#f39c12",
    "PERCENT":  "#e67e22",
    "PRODUCT":  "#1abc9c",
    "EVENT":    "#e91e63",
    "WORK_OF_ART": "#ff5722",
    "LAW":      "#607d8b",
    "CARDINAL": "#795548",
    "ORDINAL":  "#9e9e9e",
}

def get_color(label):
    return ENTITY_COLORS.get(label, "#95a5a6")

# ── spaCy NER function ────────────────────────────────────────────────────────
def run_ner_spacy(text, nlp_model, custom_patterns=None):
    if custom_patterns:
        ruler = nlp_model.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
        ruler.add_patterns(custom_patterns)
    doc = nlp_model(text)
    entities = [{"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
                for ent in doc.ents]
    return entities

# ── Rule-based fallback NER ───────────────────────────────────────────────────
def run_ner_fallback(text):
    entities = []
    patterns = [
        (r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b', 'DATE'),
        (r'\b\d{4}\b', 'DATE'),
        (r'\$[\d,]+\.?\d*', 'MONEY'),
        (r'\b\d+\.?\d*%', 'PERCENT'),
        (r'\b(Google|Apple|Microsoft|Amazon|Meta|OpenAI|Tesla|IBM|Samsung|Intel)\b', 'ORG'),
        (r'\b(USA|United States|UK|United Kingdom|France|Germany|China|India|Canada|Australia|Japan)\b', 'GPE'),
        (r'\b(New York|London|Paris|Berlin|Tokyo|Beijing|Sydney|Toronto|Dubai)\b', 'GPE'),
    ]
    for pattern, label in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            entities.append({
                "text": match.group(),
                "label": label,
                "start": match.start(),
                "end": match.end()
            })
    return sorted(entities, key=lambda x: x["start"])

def run_ner(text, custom_patterns=None):
    if nlp:
        return run_ner_spacy(text, nlp, custom_patterns)
    return run_ner_fallback(text)

# ── HTML entity highlighter ───────────────────────────────────────────────────
def highlight_entities(text, entities):
    if not entities:
        return f"<p style='font-size:16px; line-height:1.8'>{text}</p>"
    html = ""
    prev = 0
    for ent in sorted(entities, key=lambda x: x["start"]):
        start, end = ent["start"], ent["end"]
        color = get_color(ent["label"])
        html += text[prev:start]
        html += (f'<mark style="background:{color}33; border:1px solid {color}; '
                 f'border-radius:4px; padding:1px 4px; margin:0 1px; font-weight:500">'
                 f'{text[start:end]}'
                 f'<sup style="font-size:10px; color:{color}; margin-left:2px">{ent["label"]}</sup>'
                 f'</mark>')
        prev = end
    html += text[prev:]
    return f"<div style='font-size:16px; line-height:2.0; font-family:serif'>{html}</div>"

# ── Sample texts ─────────────────────────────────────────────────────────────
SAMPLE_TEXTS = {
    "News Article": (
        "Apple Inc. announced on January 15, 2024, that CEO Tim Cook will present at the World Economic Forum "
        "in Davos, Switzerland. The company, headquartered in Cupertino, California, reported revenues of "
        "$119.6 billion in Q1 2024, a 2% increase from the previous year. Microsoft and Google also released "
        "their quarterly earnings this week, with both companies beating analyst expectations."
    ),
    "Contract Excerpt": (
        "This agreement is entered into on March 1, 2024, between Acme Corporation (hereinafter 'Client'), "
        "a company registered in New York, and DataSolutions Ltd., registered in London, United Kingdom. "
        "The total contract value is $45,000 USD, payable in three installments. The project will be "
        "completed by June 30, 2024, as agreed by John Smith and Sarah Johnson during the meeting in Berlin."
    ),
    "Research Abstract": (
        "Dr. Emily Chen from Stanford University and Prof. James Wilson from MIT published a joint study "
        "in Nature on February 20, 2024. The research, funded by the National Science Foundation with a "
        "$2.3 million grant, analyzed data from 15,000 patients across New York, Los Angeles, and Chicago. "
        "The findings were presented at the Annual AI Conference in San Francisco last month."
    ),
}

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🔍 EntityRadar")
st.caption("Named Entity Recognition Tool · Built by Diyar Batyrkhan")

if not SPACY_AVAILABLE:
    st.warning("spaCy not installed — using simplified rule-based NER. pip install spacy && python -m spacy download en_core_web_sm for full NER.")
elif nlp is None:
    st.warning("spaCy model not found — run python -m spacy download en_core_web_sm")
else:
    st.success("spaCy en_core_web_sm loaded — full NER active")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["Single Text", "Bulk Upload", "Custom Entities"])

# ── TAB 1: Single Text ───────────────────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([2, 1])
    with col_left:
        sample_choice = st.selectbox("Load a sample text:", ["(paste your own)"] + list(SAMPLE_TEXTS.keys()))
        default_text = SAMPLE_TEXTS.get(sample_choice, "")
        text_input = st.text_area("Text to analyze:", value=default_text, height=180,
                                   placeholder="Paste any document, article, email, or contract...")
    with col_right:
        st.markdown("**Filter entity types:**")
        all_types = list(ENTITY_COLORS.keys())
        selected_types = st.multiselect("Show:", all_types, default=["PERSON", "ORG", "GPE", "DATE", "MONEY"])

    if st.button("Extract Entities", type="primary", use_container_width=True):
        if text_input.strip():
            entities = run_ner(text_input)
            filtered = [e for e in entities if e["label"] in selected_types] if selected_types else entities

            if not filtered:
                st.info("No entities found in the selected categories.")
            else:
                st.markdown("### Highlighted Text")
                st.markdown(highlight_entities(text_input, filtered), unsafe_allow_html=True)

                st.markdown("### Entity Breakdown")
                df_ents = pd.DataFrame(filtered)

                col1, col2 = st.columns([1, 2])
                with col1:
                    count_df = df_ents.groupby("label").size().reset_index(name="count").sort_values("count", ascending=False)
                    st.dataframe(count_df, use_container_width=True, hide_index=True)
                with col2:
                    fig = px.bar(count_df, x="label", y="count", text_auto=True,
                                 color="label",
                                 color_discrete_map={k: v for k, v in ENTITY_COLORS.items()},
                                 title="Entity Frequency")
                    fig.update_layout(showlegend=False, height=300)
                    st.plotly_chart(fig, use_container_width=True)

                export_df = df_ents[["text", "label"]].drop_duplicates()
                st.download_button("Download Entities CSV",
                                   export_df.to_csv(index=False).encode(),
                                   "entities.csv", "text/csv")

                legend_html = " ".join([
                    f'<span style="background:{c}33; border:1px solid {c}; border-radius:4px; padding:2px 8px; margin:2px; font-size:12px">{t}</span>'
                    for t, c in ENTITY_COLORS.items() if t in selected_types
                ])
                st.markdown(legend_html, unsafe_allow_html=True)
        else:
            st.warning("Please enter some text.")

# ── TAB 2: Bulk Upload ───────────────────────────────────────────────────────
with tab2:
    st.markdown("### Bulk Entity Extraction from CSV")
    st.caption("Upload a CSV with a text column — extract entities from every row.")

    sample_bulk = pd.DataFrame({
        "id": range(1, 4),
        "text": list(SAMPLE_TEXTS.values())
    })
    st.download_button("Download Sample Bulk CSV",
                       sample_bulk.to_csv(index=False).encode(),
                       "sample_bulk.csv", "text/csv")

    uploaded = st.file_uploader("Upload CSV:", type=["csv"])
    if uploaded:
        df_bulk = pd.read_csv(uploaded)
        text_col = st.selectbox("Text column:", df_bulk.columns.tolist())

        if st.button("Extract All Entities", type="primary"):
            rows = []
            prog = st.progress(0)
            for i, (_, row) in enumerate(df_bulk.iterrows()):
                text = str(row[text_col])
                ents = run_ner(text)
                for e in ents:
                    rows.append({"row_id": i, "entity_text": e["text"], "entity_type": e["label"]})
                prog.progress((i + 1) / len(df_bulk))

            if rows:
                result_df = pd.DataFrame(rows)
                st.success(f"Extracted {len(result_df)} entities from {len(df_bulk)} documents.")
                st.dataframe(result_df, use_container_width=True, hide_index=True)

                top_types = result_df["entity_type"].value_counts().head(10).reset_index()
                fig = px.bar(top_types, x="entity_type", y="count", text_auto=True,
                             title="Entity Type Distribution Across All Documents")
                st.plotly_chart(fig, use_container_width=True)

                st.download_button("Download Full Results",
                                   result_df.to_csv(index=False).encode(),
                                   "bulk_entities.csv", "text/csv")
            else:
                st.info("No entities found.")

# ── TAB 3: Custom Entities ───────────────────────────────────────────────────
with tab3:
    st.markdown("### Add Custom Entity Patterns")
    st.caption("Define your own entities (e.g., product names, internal project codes, domain-specific terms).")

    example_patterns = """[
  {"label": "PRODUCT", "pattern": "iPhone 15"},
  {"label": "PRODUCT", "pattern": "MacBook Pro"},
  {"label": "INTERNAL_CODE", "pattern": [{"LOWER": "proj"}, {"IS_DIGIT": true}]}
]"""
    custom_json = st.text_area("Custom patterns (JSON):", value=example_patterns, height=180)
    custom_text = st.text_area("Test text:", value="The new iPhone 15 and MacBook Pro were announced alongside PROJ123 initiative.",
                                height=100)

    if st.button("Test Custom Entities", type="primary"):
        try:
            import json
            patterns = json.loads(custom_json)
            if nlp:
                entities = run_ner(custom_text)
                st.markdown("### Result:")
                st.markdown(highlight_entities(custom_text, entities), unsafe_allow_html=True)
                if entities:
                    st.dataframe(pd.DataFrame(entities)[["text", "label"]], hide_index=True)
            else:
                st.warning("Custom entities require spaCy. Install with pip install spacy && python -m spacy download en_core_web_sm")
        except Exception as e:
            st.error(f"Invalid JSON: {e}")

st.markdown("---")
st.caption("Built by Diyar Batyrkhan · github.com/Diyar-1622/entityradar-ner · diyar.1batyrkhan@gmail.com")
