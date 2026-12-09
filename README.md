# Lemmata

![CI](https://github.com/oguzkoran-max/lemmata/actions/workflows/ci.yml/badge.svg) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg) ![Streamlit](https://img.shields.io/badge/Streamlit-deployed-FF4B4B.svg) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19391729.svg)](https://doi.org/10.5281/zenodo.19391729)

## Screenshot

<p align="center">
  <img src="assets/screenshot-overview.png" alt="Lemmata Overview tab: La coscienza di Zeno, 10 topics, Gibbs sampling" width="800">
</p>

<p align="center"><em>Italo Svevo, <i>La coscienza di Zeno</i>, default settings (10 topics, Gibbs sampling, seed 42). Coherence is shown with an explanation, without a quality label.</em></p>

**A multilingual LDA topic modeling platform for humanities researchers.**

---

## What is Lemmata?

Lemmata is a browser-based tool that lets humanities researchers perform LDA (Latent Dirichlet Allocation) topic modeling on literary and historical texts — without writing a single line of code.

Upload your texts, choose your language, adjust parameters, and download your results with a record of the settings and environment that produced them. You use it in a web browser with nothing to install; the analysis itself runs on the server that hosts the app (lda.lemmata.app, or your own computer if you run it locally).

**Supported languages:** Italian, English, German, French, Spanish

---

## Quick start

No installation required. Open the platform in your browser:

**[lda.lemmata.app](https://lda.lemmata.app)**

1. Select your language and POS filter in the sidebar.
2. Upload one or more files (.txt, .pdf, .odt, .docx, .epub) or paste text directly.
3. Click **Run Analysis**.
4. Explore the results across seven tabs (Overview, Topics, Topic Map, Heatmap, Distribution, Preprocessing, Export).
5. Download all outputs as a ZIP file or generate a PDF report.

---

## Features

| Feature | Description |
|---|---|
| **Multilingual NLP** | Five languages with dedicated spaCy pipelines and language-specific stopwords |
| **POS filtering** | Presets (content words, content + verbs, all open classes) or custom selection |
| **Custom stopwords** | Add domain-specific stopwords on top of the built-in lists |
| **Vocabulary pruning** | Removes words in fewer than 0.5% or more than 99% of the documents (the standard reported by Maier et al. 2020), shows what was removed, and lets you change both thresholds |
| **Coherence scoring** | C_v coherence (Röder et al. 2015) with an explanation of what it measures; no quality bands, since the earlier cut-offs had no source |
| **Interactive charts** | Altair-based interactive visualizations with hover details |
| **Topic Map** | pyLDAvis visualization with graceful fallback |
| **Preprocessing trace** | Token-level table with each token's lemma, part of speech, and whether it was kept or removed |
| **Deterministic results** | A fixed seed (default 42) with either inference method; the test suite checks that repeated runs on one machine give the same document-topic matrix |
| **Topic stability check** | Fits the model 9 more times with the seeds that follow yours and shows in how many of the 10 runs each topic recurs (measure of Agrawal, Fu and Menzies 2018) |
| **PDF report** | Auto-generated analysis report suitable for course assignments or publications |
| **ZIP export** | Tables (CSV), metrics and results (JSON) and the environment report in one download; the PDF report and the heatmap (PNG, SVG) download separately |

---

## Local installation

### 1. Clone the repository

```bash
git clone https://github.com/oguzkoran-max/lemmata.git
cd lemmata
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download spaCy language models

```bash
python -m spacy download it_core_news_sm
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
python -m spacy download fr_core_news_sm
python -m spacy download es_core_news_sm
```

### 5. Run the application

```bash
streamlit run src/lemmata/app.py
```

The application opens at `http://localhost:8501`.

---

## Architecture

Lemmata follows a modular design with strict separation of concerns. The UI layer (`app.py`) contains no business logic.

```
lemmata/
├── src/lemmata/
│   ├── app.py              # Streamlit UI only
│   ├── config.py           # Constants, language configs, slider ranges
│   ├── preprocessing.py    # spaCy NLP pipeline, POS filtering, lemmatization, trace
│   ├── modelling.py        # LDA (tomotopy Gibbs, scikit-learn variational), coherence (Gensim)
│   ├── visualisation.py    # Charts, wordclouds, pyLDAvis (zero st.* calls)
│   └── file_io.py          # File readers, ZIP/PDF export, environment report
├── tests/                  # Pytest test suite
├── examples/               # Sample texts (Italo Svevo's three novels)
├── prompts/                # Development prompt logs
├── requirements.txt        # Dependencies (spaCy language models pinned to 3.8.0)
├── pyproject.toml          # Package metadata (Python 3.11+)
└── ARCHITECTURE.md         # 200 planning decisions (March 2026); later changes in CHANGELOG.md
```

**Design decisions:**
- Two inference methods: Gibbs sampling (tomotopy), the default since v0.3.0, starting from MALLET 2.0.8's default priors (alpha sum 5, beta 0.01) and 1,000 iterations and, unlike MALLET's default, re-estimating the document-topic prior every 10 iterations after the first 200 (beta stays fixed); variational Bayes (scikit-learn), the only method before v0.3.0, still available. Other v0.3.0 changes also change results, so v0.3.0 can give a different result from an earlier release on the same texts; earlier releases are archived on Zenodo.
- Gensim CoherenceModel used independently for C_v evaluation.
- The use of spaCy and the default part-of-speech filter (NOUN, PROPN, ADJ) follow the advice of a corpus linguist (Doç. Dr. Hakan Cangır), given before development. The choice of small (sm) spaCy models was proposed by the language model during planning.

---

## Reproducibility

- **Fixed random state:** seed 42 by default, editable in Advanced settings. Gibbs sampling runs on one worker, the setting under which the tests check repeated runs.
- **Batch learning (variational method):** learning_method='batch' eliminates document-order effects.
- **Environment report:** Every analysis exports Python version, package versions, processor type, and all parameters.
- **Tested:** the test suite checks that the same data, parameters and seed give the same document-topic matrix on repeated runs on one machine. On another machine the result can differ: in one check (P062), the same analysis gave C_v 0.4757 on arm64, 0.4753 in an x86_64 container and 0.4875 on the x86_64 server of lda.lemmata.app.

---

## How it was built

Lemmata was developed by a researcher without programming expertise. In the first period (27 March – 3 April 2026, P001–P041), decisions were planned in a conversation with Claude (Opus 4.6) and the code was written by [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (Anthropic) from English prompts drafted there. The changes for v0.3.0 (November 2026, P045 onwards) did not start from single English prompts: they were discussed with the first author in Turkish-language Claude Code sessions, and the prompt logs record the model used, the decisions and who took them. P043 and P044 (July 2026) have commits but no logs.

What is documented, and its limits:

1. **Prompt log.** The prompts sent to Claude Code and summaries of their results are in the [`prompts/`](prompts/) directory. Full responses are not included.

2. **Expert input.** A corpus linguist advised on spaCy and the default part-of-speech filter before development. Most other technical decisions were proposed by the language model and accepted by the developer.

3. **Automated testing.** The test suite (218 tests in v0.3.0) checks determinism and module behaviour. It did not catch two errors found later by a validation study, both fixed in v0.3.0 (see [CHANGELOG](CHANGELOG.md)).

An article on the development process is in preparation.

---

## Citation

**All versions** (the DOI resolves to the latest):

```bibtex
@software{koran_lemmata_2026,
  author       = {Koran, Oğuz and Yücesan, Barış and Cangır, Hakan},
  title        = {Lemmata: A Multilingual LDA Topic Modeling Platform for Digital Humanities},
  year         = {2026},
  doi          = {10.5281/zenodo.19391729},
  url          = {https://lda.lemmata.app}
}
```

**Version 0.3.0:**

```bibtex
@software{koran_lemmata_2026_v030,
  author       = {Koran, Oğuz and Yücesan, Barış and Cangır, Hakan},
  title        = {Lemmata: A Multilingual LDA Topic Modeling Platform for Digital Humanities},
  version      = {0.3.0},
  year         = {2026},
  doi          = {10.5281/zenodo.24442948},
  url          = {https://lda.lemmata.app}
}
```

Click **"Cite this repository"** on the GitHub page for auto-generated citation via [`CITATION.cff`](CITATION.cff).

---

## Contributing

Contributions are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## License

MIT License. See [`LICENSE`](LICENSE).

---

## Acknowledgments

Lemmata is developed at [Ankara University](https://www.ankara.edu.tr/), School of Foreign Languages (Italian Language and Literature) and Faculty of Languages, History and Geography — DTCF (Italian Language and Literature).

The entire codebase was generated through LLM-assisted development using [Claude](https://claude.ai/) and [Claude Code](https://docs.anthropic.com/en/docs/claude-code) by [Anthropic](https://www.anthropic.com/). Built with [spaCy](https://spacy.io/), [tomotopy](https://bab2min.github.io/tomotopy/), [scikit-learn](https://scikit-learn.org/), [Gensim](https://radimrehurek.com/gensim/), [Altair](https://altair-viz.github.io/), and [Streamlit](https://streamlit.io/).
