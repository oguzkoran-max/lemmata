"""Lemmata — Streamlit application.

UI layer only.  All business logic lives in the other five modules.
This file wires config, preprocessing, modelling, visualisation, and
file_io together behind Streamlit widgets.
"""

from __future__ import annotations

import traceback
from collections import Counter
from typing import Any

import numpy as np
import streamlit as st

from lemmata.config import (
    ALLOWED_EXTENSIONS,
    APP_TITLE,
    APP_PAGE_ICON,
    APP_VERSION,
    BG_MAIN,
    BG_SIDEBAR,
    CHUNK_EACH_FILE_DEFAULT,
    CHUNK_SIZE_DEFAULT,
    CHUNK_SIZE_MAX,
    CHUNK_SIZE_MIN,
    COLOR_PRIMARY,
    CONCEPT_DOI,
    DEFAULT_POS_TAGS,
    GIBBS_ITERATIONS,
    GIBBS_ITERATIONS_MAX,
    GIBBS_ITERATIONS_MIN,
    LANGUAGE_NAMES,
    LDA_MAX_ITER,
    LDA_MAX_ITER_MAX,
    LDA_MAX_ITER_MIN,
    LDA_METHOD_DEFAULT,
    LDA_METHODS,
    MAX_DF_DEFAULT,
    MAX_FILE_SIZE_MB,
    MAX_TOTAL_SIZE_MB,
    MIN_DF_DEFAULT,
    NUM_TOPICS_DEFAULT,
    NUM_TOPICS_MAX,
    NUM_TOPICS_MIN,
    POS_PRESETS,
    RANDOM_SEED,
    STABILITY_DISPLAY_N,
    STABILITY_RUNS,
    STABILITY_TOP_WORDS,
    SUPPORTED_LANGUAGES,
    VERSION_DOIS,
    WORDS_PER_TOPIC_DEFAULT,
    WORDS_PER_TOPIC_MAX,
    WORDS_PER_TOPIC_MIN,
)
from lemmata.file_io import (
    FileReadError,
    export_figure_png,
    export_figure_svg,
    export_pdf_report,
    export_zip,
    get_environment_info,
    get_file_preview,
    get_zip_filename,
    read_files,
    text_from_paste,
)
from lemmata.modelling import (
    build_dtm,
    compute_coherence,
    run_lda,
    sweep_coherence,
    topic_stability,
)
from lemmata.preprocessing import (
    check_language_match,
    detect_language_mismatch,
    load_spacy_model,
    process_documents,
)
from lemmata.visualisation import (
    configure_altair_theme,
    create_diachronic_chart,
    create_distribution_chart,
    create_heatmap,
    create_top_lemmas_chart,
    create_topic_bars,
    create_coherence_sweep_chart,
    create_topic_map,
    create_wordcloud,
    COHERENCE_NOTE,
    fit_html_to_width,
    get_topic_color,
)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE SETUP
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_PAGE_ICON,
    layout="wide",
)

# Minimal custom CSS: hide hamburger menu, hide footer (decisions 48, 189).
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    div[data-testid="stDecoration"] {display: none;}
    .block-container {padding-top: 1rem;}
    /* Tab bar styling (P036/P037) */
    .stTabs [data-baseweb="tab-list"] {
        border-bottom: 1px solid #ddd !important;
        gap: 8px !important;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1.1rem !important;
        padding-left: 16px !important;
        padding-right: 16px !important;
        margin-right: 4px !important;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem !important;
        font-weight: 500 !important;
        color: #555 !important;
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] p {
        color: #0F6E56 !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        height: 3px !important;
        background-color: #0F6E56 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

configure_altair_theme()


# ═══════════════════════════════════════════════════════════════════════════════
# CACHED LOADERS
# ═══════════════════════════════════════════════════════════════════════════════


@st.cache_resource(show_spinner=False)
def _load_spacy(language: str):
    """Cache spaCy model across reruns (decision 53)."""
    return load_spacy_model(language)


class _UploadedBytes:
    """Minimal stand-in for Streamlit's UploadedFile (name, size, read)."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self.size = len(data)
        self._data = data

    def read(self) -> bytes:
        return self._data


# scope="session": entries are removed when the browser session ends, so
# parsed texts are not shared across sessions or kept after them (P057).
@st.cache_data(show_spinner=False, max_entries=8, ttl=3600, scope="session")
def _read_files_cached(
    files: tuple[tuple[str, bytes], ...],
) -> tuple[list[dict[str, str]], list[str]]:
    """Parse uploads once, not on every Streamlit rerun.

    Streamlit re-executes the script on each widget interaction; without
    this cache every slider move re-parsed every PDF/DOCX/EPUB.
    """
    return read_files([_UploadedBytes(name, data) for name, data in files])


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE DEFAULTS
# ═══════════════════════════════════════════════════════════════════════════════


def _init_state() -> None:
    """Ensure all session-state keys exist."""
    defaults: dict[str, Any] = {
        "results": None,
        "params": None,
        "analysis_run": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════


def citation_texts(
    version: str,
    concept_doi: str = CONCEPT_DOI,
    version_dois: dict[str, dict[str, str | int]] = VERSION_DOIS,
) -> list[tuple[str, str, str]]:
    """Return the citations shown in "How to cite" as (label, APA, BibTeX).

    The all-versions citation, with the concept DOI and no version number
    (P055), is always given. A citation of *version* follows only when
    *version_dois* lists it, with that version's DOI and year, so a version
    never shows another version's DOI (authors' decision, 9 Dec 2026, P069).
    """
    authors_apa = "Koran, O., Yücesan, B., & Cangır, H."
    title = (
        "Lemmata: A Multilingual LDA Topic Modeling Platform for "
        "Digital Humanities"
    )
    bib_authors_title = (
        "  author={Koran, O{\\u{g}}uz and Y{\\\"u}cesan, "
        "Bar{\\i}{\\c{s}} and Cang{\\i}r, Hakan},\n"
        f"  title={{{title}}},\n"
    )
    citations = [(
        "**All versions** (the DOI resolves to the latest)",
        f"{authors_apa} (2026). {title} [Computer software]. "
        f"https://doi.org/{concept_doi}",
        "@software{koran_lemmata_2026,\n"
        f"{bib_authors_title}"
        "  year={2026},\n"
        f"  doi={{{concept_doi}}},\n"
        "  url={https://lda.lemmata.app}\n"
        "}",
    )]
    listed = version_dois.get(version)
    if listed:
        doi, year = listed["doi"], listed["year"]
        bib_key = f"koran_lemmata_{year}_v" + version.replace(".", "")
        citations.append((
            f"**Version {version}**",
            f"{authors_apa} ({year}). {title} (Version {version}) "
            f"[Computer software]. https://doi.org/{doi}",
            f"@software{{{bib_key},\n"
            f"{bib_authors_title}"
            f"  version={{{version}}},\n"
            f"  year={{{year}}},\n"
            f"  doi={{{doi}}},\n"
            "  url={https://lda.lemmata.app}\n"
            "}",
        ))
    return citations


def _render_sidebar() -> dict[str, Any]:
    """Build the sidebar and return the current parameter dict."""
    with st.sidebar:
        # ── Logo (decision 131) ───────────────────────────────────────────
        st.markdown(
            f'<h1 style="margin:0;padding:0;">'
            f'<span style="color:{COLOR_PRIMARY};font-size:2.2rem;">\u03bb</span> '
            f'<span style="color:{COLOR_PRIMARY};font-weight:600;">Lemmata</span>'
            f'</h1>'
            f'<p style="color:gray;font-size:0.85rem;margin-top:-0.3rem;">'
            f"Multilingual Topic Modeling</p>",
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Language ──────────────────────────────────────────────────────
        lang_options = list(SUPPORTED_LANGUAGES.keys())
        lang_labels = LANGUAGE_NAMES
        language = st.selectbox(
            "Language",
            options=lang_options,
            format_func=lambda x: f"{lang_labels.get(x, x)} ({x})",
            # Accuracy figures: spaCy's model record (it_core_news_sm 3.8.0)
            # and the authors' measurement on UD gold standards (P047).
            help="Choose the language of your texts. Lemmata uses spaCy's "
                 "small model for that language to find lemmas, parts of "
                 "speech and stopwords. For Italian, spaCy reports 97.15% "
                 "lemma accuracy on mostly legal, news and Wikipedia "
                 "texts. On older literary Italian it is lower: in the "
                 "Lemmata team's measurement (2026), about 87% of the "
                 "nouns, proper nouns and adjectives in Manzoni's I "
                 "promessi sposi (1840) and about 76% in Dante's Commedia "
                 "received the correct lemma. Archaic forms (such as sanza, "
                 "avea, loco) can keep their own form, so check the topic "
                 "words of older texts.",
        )

        st.divider()

        # ── Parameters ────────────────────────────────────────────────────
        st.markdown("**Parameters**")

        chunk_size = st.slider(
            "Chunk size (words)",
            min_value=CHUNK_SIZE_MIN,
            max_value=CHUNK_SIZE_MAX,
            value=CHUNK_SIZE_DEFAULT,
            step=100,
            help="When you upload a single file, Lemmata splits it into "
                 "parts of about this many words, ending at sentence "
                 "boundaries; each part is one document for the model. "
                 "With several files, each file is one document unless "
                 "'Split every file into parts' below is ticked. The "
                 "default, about 1,000 words, is the segment length Schöch "
                 "(2017) used for plays; Cooper et al. (2021) used 200-word "
                 "documents for the Decameron. Report the length with your "
                 "results (Giménez Celano and Gillings 2026), and use the "
                 "same length when you compare with a published study.",
        )

        chunk_each_file = st.checkbox(
            "Split every file into parts",
            value=CHUNK_EACH_FILE_DEFAULT,
            help="Only matters when you upload several files. Unticked, "
                 "each file is one document, so three novels give three "
                 "documents and at most two topics. Ticked, every file "
                 "longer than the chunk size is split like a single file "
                 "(parts are labelled name_001, name_002, ...); shorter "
                 "files stay whole. Leave it unticked when each file is "
                 "already one unit of your study, such as a letter, a poem "
                 "or a novella.",
        )

        n_topics = st.slider(
            "Number of topics",
            min_value=NUM_TOPICS_MIN,
            max_value=NUM_TOPICS_MAX,
            value=NUM_TOPICS_DEFAULT,
            help="How many topics the model should extract from your corpus. "
                 "No number is right for every corpus: try several and read "
                 "the topics. The default (10) is that of MALLET and "
                 "scikit-learn.",
        )

        n_words = st.slider(
            "Words per topic",
            min_value=WORDS_PER_TOPIC_MIN,
            max_value=WORDS_PER_TOPIC_MAX,
            value=WORDS_PER_TOPIC_DEFAULT,
            help="Number of top words shown for each topic. The coherence "
                 "score (C_v) is computed from the same words.",
        )

        st.divider()

        # ── POS Filter (decisions 95, 143) ────────────────────────────────
        st.markdown("**POS Filter**")

        preset_name = st.selectbox(
            "Preset",
            options=list(POS_PRESETS.keys()),
            help="Which word classes are kept. The default keeps nouns, "
                 "proper nouns and adjectives, on the advice of a corpus "
                 "linguist; Schöch (2017), for example, also kept verbs. "
                 "Choose 'Custom' for any combination. This is a "
                 "methodological choice: report it with your results "
                 "(Giménez Celano and Gillings 2026).",
        )

        if preset_name == "Custom":
            all_pos = ["NOUN", "PROPN", "ADJ", "VERB", "ADV", "ADP",
                       "AUX", "DET", "NUM", "PRON"]
            pos_tags = st.multiselect(
                "Custom POS tags",
                options=all_pos,
                default=DEFAULT_POS_TAGS,
            )
        else:
            pos_tags = POS_PRESETS[preset_name]
            st.caption(f"Tags: {', '.join(pos_tags)}")

        st.divider()

        # ── Custom Stopwords ──────────────────────────────────────────────
        custom_sw_text = st.text_area(
            "Custom stopwords",
            value="",
            height=68,
            help="One word per line. Words to remove in addition to spaCy's "
                 "built-in list (624 words for Italian). spaCy gives no "
                 "source or period for its list. For older texts, check the "
                 "most frequent words: of the 296 words Cooper et al. "
                 "(2021) removed from the Decameron, 143 are not in spaCy's "
                 "Italian list (mostly character names, but also older "
                 "forms such as avea, poscia and quivi). Removing too many "
                 "words can bias the model towards what you consider "
                 "important (Schofield et al. 2017).",
        )
        custom_stopwords: set[str] = set()
        if custom_sw_text.strip():
            custom_stopwords = {
                w.strip().lower()
                for w in custom_sw_text.strip().splitlines()
                if w.strip()
            }

        # ── Advanced ──────────────────────────────────────────────────────
        with st.expander("Advanced"):
            method = st.selectbox(
                "Inference method",
                options=list(LDA_METHODS.keys()),
                index=list(LDA_METHODS.keys()).index(LDA_METHOD_DEFAULT),
                format_func=lambda m: LDA_METHODS[m],
                help="Gibbs sampling is the method of MALLET, run here with "
                     "tomotopy. It starts from MALLET 2.0.8's default priors "
                     "(alpha sum 5, beta 0.01) and runs 1,000 iterations by "
                     "default; unlike MALLET's default, it re-estimates the "
                     "document-topic prior every 10 iterations after the "
                     "first 200, and beta stays fixed. "
                     "Variational Bayes is faster and was Lemmata's only "
                     "method before v0.3.0. Other changes in v0.3.0 "
                     "(vocabulary pruning, for example) also change results, "
                     "so v0.3.0 can give a different result from an earlier "
                     "release on the same texts; earlier releases are "
                     "archived on Zenodo.",
            )
            seed = st.number_input(
                "Random seed",
                value=RANDOM_SEED,
                min_value=0,
                step=1,
                help="Fixes the random starting point. The test suite checks "
                     "that the same texts, settings and seed give the same "
                     "document-topic matrix on one machine; on another "
                     "processor type or with other package versions the "
                     "result can differ, and the environment report records "
                     "both. Record the seed with your "
                     "results (Sandve et al. 2013). Another seed can give "
                     "somewhat different topics (Giménez Celano and Gillings "
                     "2026); use 'Check topic stability' to see how much your "
                     "results depend on it.",
            )
            if method == "gibbs":
                max_iter = st.number_input(
                    "Iterations",
                    value=GIBBS_ITERATIONS,
                    min_value=GIBBS_ITERATIONS_MIN,
                    max_value=GIBBS_ITERATIONS_MAX,
                    step=100,
                    key="iterations_gibbs",
                    help="Number of Gibbs sampling iterations (MALLET "
                         "default: 1000). Increase if the results report "
                         "that the model was still changing noticeably "
                         "in the second half of the run. The document-topic "
                         "prior is re-estimated only after the first 200 "
                         "iterations, so with 100 iterations it keeps its "
                         "starting value.",
                )
            else:
                max_iter = st.number_input(
                    "Max iterations",
                    value=LDA_MAX_ITER,
                    min_value=LDA_MAX_ITER_MIN,
                    max_value=LDA_MAX_ITER_MAX,
                    step=10,
                    key="iterations_variational",
                    help="Maximum EM iterations. Fitting stops earlier once "
                         "the model has converged. Increase if the "
                         "convergence warning appears.",
                )
            # Vocabulary pruning (P047), entered as percentages of the
            # documents and passed on as proportions.
            min_df_pct = st.number_input(
                "Remove rare words: in fewer than this % of documents",
                value=MIN_DF_DEFAULT * 100,
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                format="%.1f",
                help="Words that occur in fewer than this share of the "
                     "documents are removed. The default, 0.5%, is the "
                     "standard Maier et al. (2020) report for topic models "
                     "in the social sciences. With few documents it removes "
                     "nothing: in 70 "
                     "documents, 0.5% is less than one document. 0 keeps "
                     "every rare word.",
            )
            max_df_pct = st.number_input(
                "Remove common words: in more than this % of documents",
                value=MAX_DF_DEFAULT * 100,
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                format="%.1f",
                help="Words that occur in more than this share of the "
                     "documents are removed. The default, 99%, is the "
                     "standard reported by Maier et al. (2020), after "
                     "Grimmer and Stewart (2013). 100 keeps every common "
                     "word.",
            )
            if min_df_pct >= max_df_pct:
                st.error(
                    "The rare-word share must be lower than the "
                    "common-word share."
                )

        st.divider()

        # ── Reset to defaults (decision 129) ──────────────────────────────
        if st.button("Reset to defaults", type="secondary"):
            for key in ["results", "params", "analysis_run"]:
                st.session_state[key] = None if key != "analysis_run" else False
            st.rerun()

        st.divider()

        # ── Post-analysis summary (decision 186) ─────────────────────────
        if st.session_state.get("results"):
            res = st.session_state["results"]
            c_v = res.get("coherence", {}).get("c_v")
            mi = res.get("model_info", {})
            trace = res.get("preprocessing_trace", {})
            summary_parts = [f"{mi.get('n_topics', '?')} topics"]
            if c_v is not None:
                summary_parts.append(f"C_v: {c_v:.2f}")
            summary_parts.append(
                f"{trace.get('unique_lemmas', '?')} lemmas"
            )
            with st.container(border=True):
                st.markdown(
                    f"<div style='text-align:center;font-size:0.85rem;'>"
                    f"{'  ·  '.join(summary_parts)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            st.divider()

        # ── About (decision 94) ──────────────────────────────────────────
        with st.expander("About"):
            st.markdown(
                "**Lemmata** is a browser-based, multilingual LDA topic "
                "modeling platform for humanities researchers.\n\n"
                "Built with spaCy, tomotopy, scikit-learn, Gensim, and Streamlit.\n\n"
                "**Authors:** Oğuz Koran, Barış Yücesan, Hakan Cangır\n\n"
                "**Contact:** koran@ankara.edu.tr\n\n"
                "[Source code](https://github.com/oguzkoran-max/lemmata)"
            )
            st.caption(
                "Privacy: Texts are processed in memory during your session. "
                "No data is stored permanently. No data is shared with "
                "third parties."
            )

        # ── How to cite (decision 24) ────────────────────────────────────
        with st.expander("How to cite"):
            # Cites the software (as README and CITATION.cff do); no article
            # on Lemmata has been published yet. Texts: citation_texts().
            citations = citation_texts(APP_VERSION)
            for label, apa, bibtex in citations:
                st.markdown(label)
                st.code(apa, language=None)
                st.code(bibtex, language="bibtex")
            if len(citations) == 1:
                st.caption(
                    f"Lemmata {APP_VERSION} has no version DOI listed here "
                    "yet. The DOI above covers all versions."
                )

        # ── Feedback (decision 60) ───────────────────────────────────────
        st.markdown(
            "[Report a bug · Request a feature]"
            "(https://github.com/oguzkoran-max/lemmata/issues)"
        )

        # ── Version footer (decision 47) ─────────────────────────────────
        st.caption(
            f"v{APP_VERSION} · "
            "[GitHub](https://github.com/oguzkoran-max/lemmata) · MIT License"
        )

    return {
        "language": language,
        "chunk_size": chunk_size,
        "chunk_each_file": chunk_each_file,
        "n_topics": n_topics,
        "n_words": n_words,
        "pos_tags": pos_tags,
        "custom_stopwords": custom_stopwords,
        "method": method,
        "seed": int(seed),
        "max_iter": int(max_iter),
        "min_df": round(min_df_pct / 100, 6),
        "max_df": round(max_df_pct / 100, 6),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN AREA — FILE UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════


def _render_upload() -> list[dict[str, str]]:
    """Render the file upload area and return parsed texts."""
    st.markdown(
        "Upload your text files to begin. Lemmata accepts "
        f"**{', '.join(ALLOWED_EXTENSIONS)}** files "
        f"(max {MAX_FILE_SIZE_MB} MB each, {MAX_TOTAL_SIZE_MB} MB total)."
    )

    uploaded = st.file_uploader(
        "Upload files",
        type=ALLOWED_EXTENSIONS,
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    # Text paste alternative (decision 91).
    with st.expander("Or paste text directly"):
        pasted = st.text_area(
            "Paste your text here",
            height=150,
            label_visibility="collapsed",
        )

    st.caption(
        "By uploading files you confirm that you have the right to "
        "process them. No data is stored permanently."
    )

    texts: list[dict[str, str]] = []
    warnings: list[str] = []

    if uploaded:
        texts, warnings = _read_files_cached(
            tuple((uf.name, uf.getvalue()) for uf in uploaded)
        )

        # Content-duplicate check (decision 163): same content, different names.
        dup_content = find_content_duplicates(texts)
        for msg in dup_content:
            warnings.append(msg)

        # File previews (decision 65).
        if texts:
            total_words = sum(len(t["content"].split()) for t in texts)
            with st.expander(
                f"File preview — {len(texts)} files, ~{total_words:,} words total"
            ):
                for t in texts:
                    wc = len(t["content"].split())
                    size_kb = len(t["content"].encode("utf-8")) / 1024
                    if size_kb >= 1024:
                        size_str = f"{size_kb / 1024:.1f} MB"
                    else:
                        size_str = f"{size_kb:.1f} KB"
                    preview = t["content"][:200]
                    st.markdown(
                        f"**{t['filename']}** — {size_str}, {wc:,} words"
                    )
                    st.text(preview + ("..." if len(t["content"]) > 200 else ""))
                    st.divider()

    elif pasted and pasted.strip():
        texts = [text_from_paste(pasted)]
        # Pasted text preview.
        chars = len(pasted)
        wc = len(pasted.split())
        st.caption(f"Pasted text: {chars:,} characters, ~{wc:,} words")

    for w in warnings:
        st.warning(w)

    return texts


# ═══════════════════════════════════════════════════════════════════════════════
# WELCOME SCREEN
# ═══════════════════════════════════════════════════════════════════════════════


def _render_welcome() -> None:
    """Show welcome screen for first-time visitors (decision 26)."""
    st.markdown("### Welcome to Lemmata")
    st.markdown(
        "Lemmata helps you find recurring topics in your text corpus "
        "with **LDA topic modeling**, with no coding required."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1. Upload**")
        st.markdown(
            "Upload your text files (txt, pdf, docx, odt, epub) "
            "or paste text directly."
        )
    with col2:
        st.markdown("**2. Configure**")
        st.markdown(
            "Choose language, number of topics, and filter settings "
            "in the sidebar."
        )
    with col3:
        st.markdown("**3. Analyse**")
        st.markdown(
            "Click **Run Analysis** to extract topics, visualise "
            "results, and export your findings."
        )

    with st.expander("What is topic modeling?"):
        st.markdown(
            "Topic modeling is an unsupervised machine learning method "
            "that groups words that tend to occur together in a "
            "collection of texts. LDA (Latent Dirichlet Allocation) treats "
            "each document as a mixture of topics and each topic as a "
            "distribution over words. A topic is not a theme: naming it "
            "is your interpretation.\n\n"
            "**Example:** In a literary corpus, LDA might give a topic "
            "whose most probable words are *sea*, *moon* and *night*; "
            "reading it as 'landscape' is your interpretation."
        )

    with st.expander("Sample data"):
        st.markdown(
            "To try Lemmata, use the three Italian novels by Italo Svevo "
            "(public domain) in the `examples/` folder of the "
            "[GitHub repository](https://github.com/oguzkoran-max/lemmata). "
            "Choose Italian as the language. The folder's README gives "
            "the settings."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS RUNNER
# ═══════════════════════════════════════════════════════════════════════════════


def _run_analysis(
    texts: list[dict[str, str]], params: dict[str, Any]
) -> dict[str, Any]:
    """Execute the full pipeline with st.status progress (decision 35)."""
    # Run early language check so we can show a warning even if the
    # pipeline crashes (decision 58 / P022). Since P054 it first compares
    # the texts with every supported language, and its warning is also
    # shown after a successful run (before, it appeared only on a crash).
    early_lang_warning: str | None = None
    try:
        early_lang_warning = detect_language_mismatch(texts, params["language"])
        if early_lang_warning is None:
            nlp = _load_spacy(params["language"])
            early_lang_warning = check_language_match(texts, nlp)
    except Exception:
        pass  # If the check itself fails, just skip it.

    try:
        results = _run_analysis_inner(texts, params)
    except Exception as exc:
        # Show early language warning *before* the error so the user
        # sees the likely root cause first.
        if early_lang_warning:
            st.warning(early_lang_warning)
        st.error(
            "Analysis failed. This usually happens when the text is too "
            "short, the wrong language is selected, or too few words "
            "remain after preprocessing. Try uploading a larger text or "
            "checking your language setting."
        )
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        # Clean up session state so the app remains usable.
        for key in ("results", "analysis_done"):
            st.session_state.pop(key, None)
        return {}

    if results and early_lang_warning:
        trace = results.setdefault("preprocessing_trace", {})
        if not trace.get("language_warning"):
            trace["language_warning"] = early_lang_warning
    return results


def _run_analysis_inner(
    texts: list[dict[str, str]], params: dict[str, Any]
) -> dict[str, Any]:
    """Inner pipeline — may raise on bad input."""
    with st.status("Running analysis...", expanded=True) as status:
        # Step 1: Load spaCy model.
        st.write("Loading language model...")
        nlp = _load_spacy(params["language"])

        # Step 2: Preprocess.
        st.write("Preprocessing texts...")
        processed_texts, doc_labels, trace = process_documents(
            texts=texts,
            language=params["language"],
            pos_tags=params["pos_tags"],
            custom_stopwords=params["custom_stopwords"],
            chunk_size=params["chunk_size"],
            nlp=nlp,
            chunk_each_file=params["chunk_each_file"],
        )

        if not processed_texts:
            status.update(label="Analysis failed", state="error")
            st.error(
                "No text remained after preprocessing. "
                "Try different POS filters, fewer stopwords, or check "
                "that your files match the selected language."
            )
            return {}

        # Language mismatch warning (decision 58).
        if trace.get("language_warning"):
            st.warning(trace["language_warning"])

        # Step 3: Build DTM.
        st.write("Building document-term matrix...")
        try:
            dtm, vectorizer, dtm_info = build_dtm(
                processed_texts,
                min_df=params["min_df"],
                max_df=params["max_df"],
            )
        except ValueError:
            # scikit-learn: no terms left, or the two shares cross.
            status.update(label="Analysis failed", state="error")
            st.error(
                "No words remained after removing rare and common words. "
                "Under Advanced, lower the rare-word share or raise the "
                "common-word share (the rare-word share must be lower)."
            )
            return {}

        # Clamp n_topics to doc count (decision 164). The clamped value goes
        # into the params that the results and every export carry (P062).
        clamped = apply_topic_limit(params, len(processed_texts))
        if clamped["n_topics"] != params["n_topics"]:
            st.warning(
                f"Topic count adjusted to {clamped['n_topics']} (corpus has only "
                f"{len(processed_texts)} documents)."
            )
        params = clamped
        n_topics = params["n_topics"]

        # Step 4: Run LDA.
        st.write("Fitting LDA model...")
        model, doc_topic_matrix, topics, model_info = run_lda(
            dtm=dtm,
            vectorizer=vectorizer,
            n_topics=n_topics,
            n_words=params["n_words"],
            random_seed=params["seed"],
            max_iter=params["max_iter"],
            method=params["method"],
        )

        if model_info["convergence_warning"]:
            st.warning(model_info["convergence_warning"])

        # Step 5: Coherence.
        st.write("Computing coherence scores...")
        coherence = compute_coherence(topics, processed_texts)

        # Step 6: Lemma counts for overview.
        st.write("Finalising results...")
        all_lemmas: list[str] = []
        for t in processed_texts:
            all_lemmas.extend(t.split())
        lemma_counts = dict(Counter(all_lemmas))

        # File boundaries for diachronic chart.
        file_boundaries: list[int] = []
        if len(texts) > 1:
            idx = 0
            for text_entry in texts:
                # Count how many doc_labels belong to this file.
                prefix = text_entry["filename"].rsplit(".", 1)[0]
                count = sum(1 for lb in doc_labels if lb == prefix or lb.startswith(prefix + "_"))
                idx += count
                if idx < len(doc_labels):
                    file_boundaries.append(idx)

        status.update(label="Analysis complete", state="complete")

    return {
        "model": model,
        "dtm": dtm,
        "vectorizer": vectorizer,
        "processed_texts": processed_texts,
        "doc_labels": doc_labels,
        "doc_topic_matrix": doc_topic_matrix,
        "topics": topics,
        "model_info": model_info,
        "dtm_info": dtm_info,
        "coherence": coherence,
        "preprocessing_trace": trace,
        "lemma_counts": lemma_counts,
        "file_boundaries": file_boundaries,
        "params": params,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# RESULT TABS
# ═══════════════════════════════════════════════════════════════════════════════


def resolve_topic_labels(
    topics: list[dict[str, Any]],
    custom_labels: list[str] | None = None,
) -> list[str]:
    """Return topic labels, preferring *custom_labels* if valid.

    Implements decision 33 — user-editable topic labels.

    Parameters
    ----------
    topics:
        Topic summaries from the pipeline.
    custom_labels:
        User-supplied labels.  Used only if they have the correct length.
    """
    default = [t["label"] for t in topics]
    if custom_labels and isinstance(custom_labels, list) and len(custom_labels) == len(default):
        return custom_labels
    return default


def get_topic_labels(results: dict[str, Any]) -> list[str]:
    """Convenience wrapper that reads custom labels from session_state."""
    custom = st.session_state.get("custom_topic_labels")
    return resolve_topic_labels(results["topics"], custom)


def _apply_custom_labels(results: dict[str, Any], labels: list[str]) -> None:
    """Temporarily patch topic labels in results so exports pick them up."""
    for topic, label in zip(results["topics"], labels):
        topic["label"] = label


def _render_label_editor(results: dict[str, Any]) -> None:
    """Render topic label editor in the sidebar (decision 33)."""
    topics = results["topics"]
    default_labels = [t["label"] for t in topics]
    current_labels = get_topic_labels(results)

    with st.expander("Edit topic labels"):
        edited: list[str] = []
        for i, topic in enumerate(topics):
            val = st.text_input(
                f"Topic {topic['topic_id']}",
                value=current_labels[i],
                key=f"label_edit_{topic['topic_id']}",
            )
            edited.append(val)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Apply labels", use_container_width=True):
                st.session_state["custom_topic_labels"] = edited
                st.rerun()
        with col2:
            if st.button("Reset to default", use_container_width=True):
                st.session_state.pop("custom_topic_labels", None)
                st.rerun()


def _render_results(results: dict[str, Any]) -> None:
    """Render the seven result tabs (decision 5)."""
    # Language mismatch warning — must be shown here (not in _run_analysis_inner)
    # because st.rerun() wipes any st.warning() called during the pipeline.
    lang_warn = results.get("preprocessing_trace", {}).get("language_warning")
    if lang_warn:
        st.warning(lang_warn)

    # Apply custom topic labels so they propagate to charts and exports.
    topic_labels = get_topic_labels(results)
    _apply_custom_labels(results, topic_labels)

    tab_names = [
        "Overview", "Topics", "Topic Map",
        "Heatmap", "Distribution", "Preprocessing", "Export",
    ]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        _tab_overview(results, topic_labels)
    with tabs[1]:
        _tab_topics(results)
    with tabs[2]:
        _tab_topic_map(results)
    with tabs[3]:
        _tab_heatmap(results, topic_labels)
    with tabs[4]:
        _tab_distribution(results, topic_labels)
    with tabs[5]:
        _tab_preprocessing(results)
    with tabs[6]:
        _tab_export(results)


# ── Overview Tab ──────────────────────────────────────────────────────────────


def _tab_overview(results: dict[str, Any], topic_labels: list[str]) -> None:
    """Overview tab: coherence, DTM info, top lemmas (decisions 5, 41, 92, 103)."""
    coherence = results["coherence"]
    model_info = results["model_info"]
    dtm_info = results["dtm_info"]

    # Coherence display (decision 41; no quality bands since P046).
    c_v = coherence["c_v"]
    with st.container(border=True):
        st.markdown(f"**Coherence (C_v): {c_v:.4f}**")
        st.caption(COHERENCE_NOTE)

    # Convergence warning (decision 124) — shown here so it survives st.rerun().
    if model_info.get("convergence_warning"):
        st.warning(model_info["convergence_warning"])

    # Metrics row.
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Topics", model_info["n_topics"])
    col2.metric("Perplexity", f"{model_info['perplexity']:.1f}")
    col3.metric("Log-likelihood", f"{model_info['log_likelihood']:.1f}")
    col4.metric("Documents", dtm_info["n_docs"])
    st.caption(
        f"Inference: {LDA_METHODS[model_info['method']]}, "
        f"{model_info['iterations_used']} iterations, "
        f"seed {model_info['random_seed']}."
    )
    ll_change = model_info.get("ll_change_second_half")
    if ll_change:
        pct, first, last = ll_change
        st.caption(
            f"How settled is the model? Between iterations {first} and "
            f"{last}, its fit to the texts (log-likelihood per word) changed "
            f"by {pct:+.2f}%. The closer to 0, the more settled the model."
        )

    # DTM transparency (decision 103).
    with st.container(border=True):
        st.markdown("**Document-Term Matrix**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Vocabulary (total)", f"{dtm_info['vocabulary_total']:,}")
        c2.metric("Vocabulary (kept)", f"{dtm_info['vocabulary_kept']:,}")
        c3.metric(
            "Terms removed",
            f"{dtm_info['terms_removed']:,} "
            f"({dtm_info['terms_removed_share']:.1%})",
        )
        # What the thresholds removed (P047).
        n_docs = dtm_info["n_docs"]
        if dtm_info["rare_cutoff_docs"] > 0:
            rare = (
                f"{dtm_info['terms_removed_rare']:,} rare terms (in "
                f"{dtm_info['rare_cutoff_docs']:,} of {n_docs:,} documents "
                f"or fewer)"
            )
        else:
            rare = "no rare terms (the threshold is below one document)"
        if dtm_info["common_cutoff_docs"] == n_docs:
            common = (
                f"{dtm_info['terms_removed_common']:,} common terms (in "
                f"all {n_docs:,} documents)"
            )
        elif dtm_info["common_cutoff_docs"] < n_docs:
            common = (
                f"{dtm_info['terms_removed_common']:,} common terms (in "
                f"{dtm_info['common_cutoff_docs']:,} documents or more)"
            )
        else:
            common = "no common terms"
        st.caption(
            f"Removed {rare} and {common}. The removed terms account for "
            f"{dtm_info['tokens_removed_share']:.1%} of all word "
            f"occurrences. Thresholds can be changed under Advanced: "
            f"min_df={dtm_info['min_df']}, max_df={dtm_info['max_df']}. "
            f"DTM shape: {dtm_info['dtm_shape'][0]} documents "
            f"× {dtm_info['dtm_shape'][1]} terms."
        )
        if dtm_info["docs_emptied"]:
            st.warning(
                f"{dtm_info['docs_emptied']} documents have no words left "
                "after rare and common words were removed."
            )

    # Per-topic coherence.
    if coherence.get("per_topic"):
        with st.expander("Per-topic coherence"):
            for label, val in zip(topic_labels, coherence["per_topic"]):
                st.text(f"{label}: {val:.4f}")

    # Coherence sweep (decision 6). Since P046 it shows the curve but names no
    # "optimal" number: automated coherence does not reliably agree with human
    # judgements (Hoyle et al. 2021; Chang et al. 2009).
    with st.expander("Compare numbers of topics"):
        st.markdown(
            "Fits the model with each number of topics from 2 to 15 and plots "
            "its coherence (C_v). The curve can help you decide which numbers "
            "to try, but it does not pick the best one: automated coherence "
            "does not reliably agree with human judgements of topics (Hoyle et "
            "al. 2021; Chang et al. 2009), and there is little guidance on an "
            "optimal number of topics (Gim\u00e9nez Celano and Gillings 2026). "
            "Run the analysis with the numbers you want to compare and read "
            "their topics."
        )
        if st.button("Run Coherence Sweep", type="primary"):
            progress_bar = st.progress(0, text="Starting sweep...")

            def _sweep_progress(current: int, total: int) -> None:
                frac = current / total if total else 1.0
                progress_bar.progress(
                    frac,
                    text=f"Testing k={current + topic_range[0]}... ({current}/{total})",
                )

            topic_range = (2, 15)
            sweep_results = sweep_coherence(
                processed_texts=results["processed_texts"],
                dtm=results["dtm"],
                vectorizer=results["vectorizer"],
                topic_range=topic_range,
                n_words=results["params"]["n_words"],
                random_seed=results["params"]["seed"],
                max_iter=results["params"]["max_iter"],
                progress_callback=_sweep_progress,
                method=results["params"]["method"],
            )
            st.session_state["sweep_results"] = sweep_results
            progress_bar.empty()

        if st.session_state.get("sweep_results"):
            sr = st.session_state["sweep_results"]
            fig = create_coherence_sweep_chart(
                sr["k_values"],
                sr["coherence_scores"],
                current_k=model_info["n_topics"],
            )
            st.pyplot(fig)

            best_k = sr["best_k"]
            best_score = sr["coherence_scores"][sr["k_values"].index(best_k)]
            st.info(
                f"The highest C_v ({best_score:.4f}) is at {best_k} topics. "
                "This alone does not make it the best number: change the "
                "topic count in the sidebar, re-run the analysis for each "
                "number you want to compare, and read the topics."
            )

    # Topic stability (P046).
    seed = model_info["random_seed"]
    with st.expander(f"Check topic stability ({STABILITY_RUNS} runs)"):
        st.markdown(
            "A topic model starts from a random state, so another seed can give "
            f"different topics. This check fits the same model {STABILITY_RUNS - 1} "
            f"more times with seeds {seed + 1} to {seed + STABILITY_RUNS - 1} and "
            f"counts, for each topic, the runs (this one included) in which a topic "
            f"sharing at least {STABILITY_DISPLAY_N} of its top {STABILITY_TOP_WORDS} "
            "words appears. The measure follows Agrawal, Fu and Menzies (2018). "
            "Giménez Celano and Gillings (2026) recommend running a model "
            "several times and giving more interpretive weight to what stays "
            "stable across runs."
        )
        if st.button("Run Stability Check"):
            progress_bar = st.progress(0, text="Starting stability check...")

            def _stability_progress(current: int, total: int) -> None:
                frac = current / total if total else 1.0
                progress_bar.progress(frac, text=f"Run {min(current + 1, total)} of {total}...")

            st.session_state["stability_results"] = topic_stability(
                dtm=results["dtm"],
                vectorizer=results["vectorizer"],
                n_topics=model_info["n_topics"],
                random_seed=seed,
                max_iter=results["params"]["max_iter"],
                method=results["params"]["method"],
                reference_model=results["model"],
                progress_callback=_stability_progress,
            )
            progress_bar.empty()

        stab = st.session_state.get("stability_results")
        if stab:
            import pandas as pd

            n, runs = STABILITY_DISPLAY_N, stab["n_runs"]
            column = f"Runs with ≥{n} of the top {stab['top_n']} words"
            rows = [
                {
                    "Topic": topic_labels[rank],
                    column: f"{round(stab['per_topic'][n][raw] * runs)}/{runs}",
                }
                for rank, raw in enumerate(model_info["prevalence_order"])
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(
                f"Median share of runs over all topics (R{n}): {stab['r_n'][n]:.2f}. "
                "R for 1 to "
                f"{stab['top_n']} shared words: "
                + ", ".join(f"{stab['r_n'][k]:.2f}" for k in sorted(stab["r_n"]))
                + f". Seeds {stab['seeds'][0]}–{stab['seeds'][-1]}."
            )

    # Top lemmas (decision 92).
    st.markdown("**Top Lemmas (pre-LDA)**")
    chart = create_top_lemmas_chart(results["lemma_counts"])
    st.altair_chart(chart, use_container_width=False)

    # What's next guide.
    with st.expander("What to do next?"):
        st.markdown(
            "- **Review Topics:** Go to the **Topics** tab to examine each "
            "topic's words and representative text excerpts.\n"
            "- **Check Distribution:** See which topics dominate which parts "
            "of your corpus in the **Distribution** tab.\n"
            "- **Explore the Map:** The **Topic Map** shows how topics "
            "relate to each other.\n"
            "- **Export:** Download your results as CSV, PDF, or a complete "
            "ZIP archive from the **Export** tab."
        )


# ── Topics Tab ────────────────────────────────────────────────────────────────


def _tab_topics(results: dict[str, Any]) -> None:
    """Topics tab: selector, bar/wordcloud, table, excerpts (decisions 15, 33, 39, 51, 93, 149)."""
    topics = results["topics"]

    # Topic interpretation guide (decision 39).
    with st.expander("How to interpret topics"):
        st.markdown(
            "**Topics are statistical word clusters, not themes.** LDA groups "
            "words that frequently co-occur across your documents. The "
            "**weight** indicates how strongly a word is associated with the "
            "topic.\n\n"
            "Your role as a scholar is to interpret *why* these words appear "
            "together. Ask: What context connects these words? Which parts of "
            "the text drive this topic? Does this cluster reflect a theme, a "
            "character, a setting, or a stylistic pattern?\n\n"
            "**Tips:**\n"
            "- Use the **Representative Excerpt** below to see how a topic "
            "appears in context.\n"
            "- Check the **Distribution** tab to see *where* each topic "
            "appears across your corpus.\n"
            "- If a topic seems noisy, try adding custom stopwords or "
            "adjusting POS filters in the sidebar."
        )

    # Topic selector (decision 149).
    selected_label = st.selectbox(
        "Select topic",
        options=[t["label"] for t in topics],
    )
    topic = next(t for t in topics if t["label"] == selected_label)
    color = get_topic_color(topic["topic_id"])

    # Bar chart / wordcloud toggle (decision 15).
    view = st.radio(
        "View", ["Bar chart", "Word cloud"], horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Bar chart":
        chart = create_topic_bars(topic, color=color)
        st.altair_chart(chart, use_container_width=False)
    else:
        fig = create_wordcloud(topic, color=color)
        st.pyplot(fig, use_container_width=False)

    # Word + weight table (decision 51).
    with st.expander("Word details"):
        import pandas as pd

        df = pd.DataFrame({
            "Rank": range(1, len(topic["words"]) + 1),
            "Word": topic["words"],
            "Weight": [f"{w:.6f}" for w in topic["weights"]],
        })
        st.dataframe(df, hide_index=True, height=400)

    # Representative excerpt (decision 93).
    with st.expander("Representative document excerpt"):
        _show_representative_excerpt(results, topic)


def _show_representative_excerpt(
    results: dict[str, Any], topic: dict[str, Any]
) -> None:
    """Show the document with the highest weight for this topic."""
    tid = topic["topic_id"] - 1  # 0-indexed in the matrix
    matrix = np.asarray(results["doc_topic_matrix"])
    labels = results["doc_labels"]
    processed = results["processed_texts"]

    if tid < matrix.shape[1]:
        best_doc = int(np.argmax(matrix[:, tid]))
        st.markdown(f"**{labels[best_doc]}** (weight: {matrix[best_doc, tid]:.4f})")
        # Show first 200 words of the processed text.
        words = processed[best_doc].split()
        st.text(" ".join(words[:200]) + ("..." if len(words) > 200 else ""))
    else:
        st.info("No representative document available.")


# ── Topic Map Tab ─────────────────────────────────────────────────────────────


def _tab_topic_map(results: dict[str, Any]) -> None:
    """Topic Map tab: pyLDAvis or fallback (decision 16, lazy load 69)."""
    st.markdown("**Topic Map**")
    st.caption("Interactive visualisation of topic distances and prevalence.")

    result = create_topic_map(
        results["model"], results["dtm"], results["vectorizer"],
        topic_order=results["model_info"]["prevalence_order"],
    )

    if isinstance(result, str):
        # pyLDAvis HTML, scaled to the column width (it draws at about
        # 1,210 x 844 px, wider than the column, so its right panel was cut).
        import streamlit.components.v1 as components
        components.html(fit_html_to_width(result), height=850, scrolling=True)
    else:
        # Altair fallback.
        st.altair_chart(result, use_container_width=False)


# ── Heatmap Tab ───────────────────────────────────────────────────────────────


def _tab_heatmap(results: dict[str, Any], topic_labels: list[str]) -> None:
    """Heatmap tab (decisions 145, 150)."""
    chart = create_heatmap(
        np.asarray(results["doc_topic_matrix"]),
        results["doc_labels"],
        topic_labels,
    )
    st.altair_chart(chart, use_container_width=False)

    # Download buttons (gracefully skip if vl-convert is unavailable).
    try:
        png = export_figure_png(chart)
        svg = export_figure_svg(chart)
    except Exception:
        png, svg = None, None
    if png or svg:
        col1, col2 = st.columns(2)
        if png:
            with col1:
                st.download_button(
                    "Download PNG",
                    data=png,
                    file_name="heatmap.png",
                    mime="image/png",
                    key="heatmap_png",
                )
        if svg:
            with col2:
                st.download_button(
                    "Download SVG",
                    data=svg,
                    file_name="heatmap.svg",
                    mime="image/svg+xml",
                    key="heatmap_svg",
                )


# ── Distribution Tab ─────────────────────────────────────────────────────────


def _tab_distribution(results: dict[str, Any], topic_labels: list[str]) -> None:
    """Distribution tab: stacked bar + diachronic (decisions 114, 115)."""
    matrix = np.asarray(results["doc_topic_matrix"])
    labels = results["doc_labels"]

    _MAX_DIST_DOCS = 50

    st.markdown("**Document-Topic Distribution**")

    if len(labels) > _MAX_DIST_DOCS:
        # Show top-50 documents by dominant topic weight for performance.
        dominant_weights = matrix.max(axis=1)
        top_idx = np.argsort(dominant_weights)[::-1][:_MAX_DIST_DOCS]
        top_idx = np.sort(top_idx)  # Preserve document order.
        matrix_sub = matrix[top_idx]
        labels_sub = [labels[i] for i in top_idx]
        st.info(
            f"Showing top {_MAX_DIST_DOCS} of {len(labels)} documents "
            f"(by dominant topic weight) for performance."
        )
        chart = create_distribution_chart(matrix_sub, labels_sub, topic_labels)
    else:
        chart = create_distribution_chart(matrix, labels, topic_labels)
    st.pyplot(chart)

    st.divider()

    st.markdown("**Diachronic View**")
    st.caption("Topic weights across document order. Dashed lines mark file boundaries.")
    diachr = create_diachronic_chart(
        matrix, labels, topic_labels,
        file_boundaries=results.get("file_boundaries"),
    )
    st.pyplot(diachr)


# ── Preprocessing Tab ────────────────────────────────────────────────────────


def _tab_preprocessing(results: dict[str, Any]) -> None:
    """Preprocessing tab: summary + detailed token table (decisions 17, 59)."""
    trace = results["preprocessing_trace"]

    # Summary (decision 17).
    with st.container(border=True):
        st.markdown("**Preprocessing Summary**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Original tokens", f"{trace['original_tokens']:,}")
        col2.metric("After stopwords", f"{trace['after_stopwords']:,}")
        col3.metric("Final lemmas", f"{trace['final_lemmas']:,}")

        c1, c2 = st.columns(2)
        c1.metric("Unique lemmas", f"{trace['unique_lemmas']:,}")
        c2.metric("Documents/chunks", f"{trace['chunks_created']:,}")

    # Per-file chunk summary (decision 104).
    per_file = compute_per_file_chunks(
        results["doc_labels"],
        trace.get("per_document", []),
    )
    if len(per_file) > 1 or (per_file and per_file[0]["chunks"] > 1):
        import pandas as pd

        with st.container(border=True):
            st.markdown("**Per-File Chunk Distribution**")
            df = pd.DataFrame(per_file).rename(columns={
                "file": "Source File",
                "total_tokens": "Tokens",
                "chunks": "Chunks",
                "avg_tokens": "Avg Chunk Size",
            })
            st.dataframe(df, hide_index=True)

            imbalance = check_chunk_imbalance(per_file)
            if imbalance:
                st.info(imbalance)

    # Stopword transparency (decision 59).
    with st.container(border=True):
        st.markdown("**Stopword Removal**")
        st.text(
            f"Stopwords removed: {trace['stopwords_removed_total']:,} "
            f"(built-in list: {trace['stopwords_removed_builtin']:,}, "
            f"custom list: {trace['stopwords_removed_custom']:,}, "
            f"on both lists: {trace['stopwords_removed_both']:,})"
        )
        if trace["custom_stopwords"]:
            st.caption(f"Custom: {', '.join(trace['custom_stopwords'])}")

    if trace.get("empty_chunks_removed", 0) > 0:
        st.info(
            f"{trace['empty_chunks_removed']} empty chunks were "
            "silently removed during processing."
        )

    # Warnings.
    for w in trace.get("warnings", []):
        st.warning(w)

    # Detailed per-document trace (decision 17).
    with st.expander("Per-document details"):
        import pandas as pd

        rows = []
        for d in trace.get("per_document", []):
            rows.append({
                "Document": d["label"],
                "Tokens": d["original_tokens"],
                "Stopwords (built-in)": d["stopwords_builtin"],
                "Stopwords (custom)": d["stopwords_custom"],
                "POS matched": d["pos_matched"],
                "Final lemmas": d["final_lemmas"],
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, height=400)

    # Token-level detail (very detailed).
    with st.expander("Token-level detail"):
        import pandas as pd

        doc_options = [d["label"] for d in trace.get("per_document", [])]
        if doc_options:
            sel = st.selectbox("Select document", options=doc_options, key="token_doc")
            doc_trace = next(
                (d for d in trace["per_document"] if d["label"] == sel), None
            )
            if doc_trace and doc_trace.get("token_details"):
                st.dataframe(
                    pd.DataFrame(doc_trace["token_details"]),
                    hide_index=True,
                    height=400,
                )


# ── Export Tab ────────────────────────────────────────────────────────────────


def _tab_export(results: dict[str, Any]) -> None:
    """Export tab: ZIP, PDF, individual downloads (decisions 45, 108, 117)."""
    params = results["params"]

    st.markdown("**Export Results**")

    # Main ZIP (decision 45).
    zip_bytes = export_zip(results, params)
    zip_name = get_zip_filename(params["language"], params["n_topics"])
    st.download_button(
        "Download ZIP (all files)",
        data=zip_bytes,
        file_name=zip_name,
        mime="application/zip",
        key="export_zip",
    )

    st.divider()

    # PDF report.
    try:
        pdf_bytes = export_pdf_report(results, params)
        st.download_button(
            "Download PDF report",
            data=pdf_bytes,
            file_name="lemmata_report.pdf",
            mime="application/pdf",
            key="export_pdf",
        )
    except RuntimeError as exc:
        st.warning(str(exc))

    st.divider()

    # Individual CSV/JSON downloads.
    st.markdown("**Individual files**")
    col1, col2 = st.columns(2)

    with col1:
        # Re-generate CSVs from the ZIP helper functions.
        from lemmata.file_io import (
            _topics_to_csv,
            _doc_topic_to_csv,
            _preprocessing_to_csv,
        )

        st.download_button(
            "topic_words.csv",
            data=_topics_to_csv(results["topics"]),
            file_name="topic_words.csv",
            mime="text/csv",
            key="dl_topic_words",
        )
        st.download_button(
            "doc_topic_matrix.csv",
            data=_doc_topic_to_csv(
                results["doc_topic_matrix"],
                results["doc_labels"],
                results["topics"],
            ),
            file_name="doc_topic_matrix.csv",
            mime="text/csv",
            key="dl_doc_topic",
        )

    with col2:
        st.download_button(
            "preprocessing_summary.csv",
            data=_preprocessing_to_csv(results["preprocessing_trace"]),
            file_name="preprocessing_summary.csv",
            mime="text/csv",
            key="dl_preproc",
        )
        env_info = get_environment_info(params)
        from lemmata.file_io import _to_json

        st.download_button(
            "environment.json",
            data=_to_json(env_info),
            file_name="environment.json",
            mime="application/json",
            key="dl_env",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# CORPUS SAFEGUARDS (decisions 128, 164)
# ═══════════════════════════════════════════════════════════════════════════════


def estimate_n_documents(
    texts: list[dict[str, str]], chunk_size: int, chunk_each_file: bool = False,
) -> int:
    """Estimate how many documents/chunks the pipeline will produce.

    For multiple files: one document per file, or, with *chunk_each_file*,
    approximate chunks per file for files longer than *chunk_size* (P052).
    For a single file: approximate chunks = total words / chunk_size.
    """
    if not texts:
        return 0
    if len(texts) > 1 and not chunk_each_file:
        return len(texts)
    total = 0
    for entry in texts:
        word_count = len(entry["content"].split())
        if len(texts) > 1 and word_count <= chunk_size:
            total += 1
        else:
            total += max(1, round(word_count / chunk_size))
    return total


def calc_topic_max(n_docs: int) -> int:
    """Max sensible topic count for *n_docs* documents (decision 164)."""
    return max(NUM_TOPICS_MIN, n_docs // 2)


def apply_topic_limit(params: dict[str, Any], n_docs: int) -> dict[str, Any]:
    """Return *params* with ``n_topics`` limited to *n_docs* (decision 164).

    When the count is lowered, a new dict is returned that keeps the user's
    value as ``n_topics_requested``, so the ZIP name, the JSON files and the
    PDF report all show the number the model was fitted with (P062).
    Otherwise *params* is returned unchanged.
    """
    n_topics = min(params["n_topics"], calc_topic_max(n_docs))
    if n_topics == params["n_topics"]:
        return params
    return {**params, "n_topics": n_topics, "n_topics_requested": params["n_topics"]}


def find_content_duplicates(texts: list[dict[str, str]]) -> list[str]:
    """Detect files with identical content even if filenames differ (decision 163).

    Compares first 500 characters + word count as a fast fingerprint.
    """
    warnings: list[str] = []
    fingerprints: dict[tuple[str, int], str] = {}
    for t in texts:
        content = t["content"]
        fp = (content[:500], len(content.split()))
        if fp in fingerprints:
            warnings.append(
                f"'{t['filename']}' appears to have the same content as "
                f"'{fingerprints[fp]}'. Remove one if this was unintentional."
            )
        else:
            fingerprints[fp] = t["filename"]
    return warnings


def compute_per_file_chunks(
    doc_labels: list[str],
    per_document: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group chunks by source file and compute summary stats (decision 104).

    Returns a list of dicts with keys: file, chunks, total_tokens, avg_tokens.
    """
    from collections import OrderedDict

    file_data: OrderedDict[str, dict[str, Any]] = OrderedDict()
    token_lookup = {d["label"]: d.get("original_tokens", 0) for d in per_document}

    for label in doc_labels:
        # Chunk labels are "filename_001"; non-chunked are just "filename".
        parts = label.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            file_prefix = parts[0]
        else:
            file_prefix = label

        if file_prefix not in file_data:
            file_data[file_prefix] = {"chunks": 0, "total_tokens": 0}
        file_data[file_prefix]["chunks"] += 1
        file_data[file_prefix]["total_tokens"] += token_lookup.get(label, 0)

    rows: list[dict[str, Any]] = []
    for name, data in file_data.items():
        avg = data["total_tokens"] // data["chunks"] if data["chunks"] else 0
        rows.append({
            "file": name,
            "chunks": data["chunks"],
            "total_tokens": data["total_tokens"],
            "avg_tokens": avg,
        })
    return rows


def check_chunk_imbalance(
    per_file: list[dict[str, Any]], threshold: float = 3.0,
) -> str | None:
    """Warn if largest file produced many more chunks than smallest."""
    if len(per_file) < 2:
        return None
    counts = [f["chunks"] for f in per_file]
    smallest = min(counts)
    largest = max(counts)
    if smallest == 0:
        return None
    ratio = largest / smallest
    if ratio >= threshold:
        big = next(f["file"] for f in per_file if f["chunks"] == largest)
        small = next(f["file"] for f in per_file if f["chunks"] == smallest)
        return (
            f"{big} produced {ratio:.0f}x more chunks than {small}. "
            "Topics may be more influenced by longer texts."
        )
    return None


def estimate_analysis_time(
    n_documents: int, n_topics: int, total_words: int,
) -> int:
    """Estimate analysis time in seconds (decision 161).

    Formula: base (2s) + docs * topics * 0.05s + words / 10000 * 0.5s,
    rounded to the nearest 5 seconds.
    """
    raw = 2.0 + (n_documents * n_topics * 0.05) + (total_words / 10000 * 0.5)
    # Round to nearest 5.
    return max(5, int(round(raw / 5) * 5))


def check_imbalanced_corpus(
    texts: list[dict[str, str]], threshold: float = 10.0,
) -> str | None:
    """Return a warning string if corpus file sizes are highly imbalanced.

    Only applies to multi-file uploads (decision 128).
    """
    if len(texts) < 2:
        return None
    word_counts = [len(t["content"].split()) for t in texts]
    smallest = min(word_counts)
    largest = max(word_counts)
    if smallest == 0:
        return None
    ratio = largest / smallest
    if ratio >= threshold:
        return (
            f"Large size difference detected between files "
            f"(largest is {ratio:.0f}x bigger than smallest). "
            "This may cause topics to be dominated by the larger file. "
            "Consider using similar-length texts or adjusting chunk size."
        )
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    """Application entry point."""
    params = _render_sidebar()
    texts = _render_upload()

    has_files = len(texts) > 0

    # Corpus safeguards (decisions 128, 164).
    if has_files:
        est_docs = estimate_n_documents(
            texts, params["chunk_size"], params["chunk_each_file"],
        )
        topic_max = calc_topic_max(est_docs)

        if params["n_topics"] > topic_max:
            st.warning(
                f"You have ~{est_docs} documents. Using more than "
                f"{topic_max} topics may produce unreliable results. "
                "Consider reducing the topic count."
            )

        imbalance_msg = check_imbalanced_corpus(texts)
        if imbalance_msg:
            st.info(imbalance_msg)

        # Estimated analysis time (decision 161).
        total_words = sum(len(t["content"].split()) for t in texts)
        est_secs = estimate_analysis_time(est_docs, params["n_topics"], total_words)
        time_msg = f"Estimated analysis time: ~{est_secs}s"
        if est_secs > 60:
            time_msg += (
                ". This is a large corpus. Consider reducing chunk size "
                "or topic count for faster results."
            )

    # Run Analysis button in sidebar (decision 55).
    with st.sidebar:
        if has_files:
            st.caption(time_msg)
        run_clicked = st.button(
            "\u25b6\ufe0f Run Analysis",
            type="primary",
            use_container_width=True,
            disabled=not has_files,
        )

    if not has_files and not st.session_state.get("analysis_run"):
        _render_welcome()
        return

    if run_clicked:
        # Clear previous results (decision 44).
        if st.session_state.get("analysis_run"):
            st.info("Previous results cleared. Download them first if needed.")
        st.session_state["results"] = None
        st.session_state["analysis_run"] = False
        st.session_state.pop("custom_topic_labels", None)
        st.session_state.pop("sweep_results", None)
        st.session_state.pop("stability_results", None)

        try:
            results = _run_analysis(texts, params)
            if results:
                st.session_state["results"] = results
                st.session_state["params"] = params
                st.session_state["analysis_run"] = True
                st.rerun()
        except Exception as exc:
            st.error(
                f"Analysis failed: {exc}\n\n"
                "Try different parameters or check your input files."
            )
            with st.expander("Technical details"):
                st.code(traceback.format_exc())

    if st.session_state.get("results"):
        # Sidebar label editor (decision 33).
        with st.sidebar:
            _render_label_editor(st.session_state["results"])
        _render_results(st.session_state["results"])


main()
