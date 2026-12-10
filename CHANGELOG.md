# Changelog

All notable changes to Lemmata will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- "How to cite" gives the version citation of 0.3.1, with its Zenodo
  version DOI 10.5281/zenodo.25040410, archived on 2026-12-10 (P070).
  Until now the released 0.3.1 showed the all-versions citation only.

## [0.3.1] — 2026-12-10

Documentation, website and interface text only (P069). Preprocessing,
modelling and every other part of the code that produces results are
unchanged from 0.3.0.

### Changed
- The reproducibility wording (README, CITATION.cff, the website and the
  seed's help text) says only what the test suite checks: two runs with
  the same seed on the same machine give the same document-topic matrix.
  On other machines results can differ: the same analysis gave C_v 0.4757
  on arm64, 0.4753 in an x86_64 container and 0.4875 on the x86_64 server
  of lda.lemmata.app (P062). This replaces the 0.3.0 statement (P063) that
  the same data, settings, seed, package versions and processor type give
  the same results, which the tests do not check across machines.
- Gibbs sampling is described in full in the README, CITATION.cff and the
  "Inference method" help: it starts from MALLET 2.0.8's default priors
  (alpha sum 5, beta 0.01) and 1,000 iterations and, unlike MALLET's
  default, re-estimates the document-topic prior every 10 iterations after
  the first 200; beta stays fixed. This replaces "MALLET's (main) default
  settings" (P056). The "Iterations" help adds that with 100 iterations
  the prior keeps its starting value. The website gives a shorter form.
- Citation (README, website, "How to cite"): two labelled citations, all
  versions (concept DOI 10.5281/zenodo.19391729, no version number) and
  version 0.3.0 (10.5281/zenodo.24442948). "How to cite" gives a version
  citation only for a version whose DOI and year are listed in `config.py`
  (`VERSION_DOIS`). Lemmata's releases are archived by Zenodo's GitHub
  integration, and a release has its version DOI only once Zenodo has
  archived it, so 0.3.1 shows the all-versions citation and a note.
  Before, the app labelled the concept DOI with its own version number.
  CITATION.cff keeps the concept DOI and no longer gives a version number,
  so GitHub's "Cite this repository" gives the all-versions citation.
- "What is topic modeling?" no longer presents topics as themes the model
  finds: naming a topic is the reader's interpretation, as the Topics tab
  and the website already said.
- "About" gives the contact address.
- README: "How it was built" describes both development periods (P001–P041
  and, from P045, the changes for v0.3.0); ARCHITECTURE.md is described as
  the 200 planning decisions of March 2026, with later changes in this
  changelog.
- Website: the home page no longer calls the instruments "reproducible"
  or speaks of the "limits" that shaped a result; the LDA page drops
  "rigorous", "sensible defaults" and "every choice and limit in view",
  says that the comparison with a published study (Cooper et al. 2021) was
  made in Italian only, and says which records hold the settings and the
  priors.

### Corrections to the 0.3.0 entry
The 0.3.0 entry is left as released. Three of its statements are
corrected here:
- "a validation study that reproduced Cooper et al. (2021, *Decameron*)":
  the study compared results of Lemmata v0.2.0 and of MALLET on the
  *Decameron* with the findings of Cooper et al. (2021) (P045).
- "To reproduce an earlier result exactly, use the release that produced
  it": using that release does not by itself give the same result on
  another machine (see above). Earlier releases are archived on Zenodo.
- "Method, iterations used and priors in the results caption,
  `metrics.json` and the environment report": the results caption shows
  the method, the iterations used and the seed; the priors are in
  `metrics.json` and `analysis_results.json`; the environment report
  records the settings, including the method, and the package versions,
  not the priors.

## [0.3.0] — 2026-11-22

Changes follow a validation study that reproduced Cooper et al. (2021,
*Decameron*) with Lemmata v0.2.0 and with MALLET. See prompt log P045.

### Added
- The environment report (PDF, ZIP, environment.json) records the
  processor type, the instruction set tomotopy uses (e.g. avx2, arm64)
  and the numpy and scipy versions (P062).
- The environment report (PDF, ZIP, environment.json) records the spaCy
  language model and its version (P059).
- "Split every file into parts" in the sidebar (P052). With several
  files, each file is one document unless it is ticked; ticked, every
  file longer than the chunk size is split as a single file is, and
  shorter files stay whole. The three Svevo novels in `examples/` give
  327 documents instead of 3, so 10 topics can be fitted instead of at
  most 2. Ticked by default, so several long files are now split;
  untick it for one document per file, the only behaviour before this
  release. Files no longer than the chunk size are processed as before.
  The setting is saved with the other parameters.
- Gibbs sampling inference (tomotopy), now the default method. Defaults
  are MALLET 2.0.8's (alpha sum 5, beta 0.01, 1000 iterations, burn-in
  200) with hyperparameter optimisation every 10 iterations, as in
  little-mallet-wrapper. They were fixed before any validation run.
  tomotopy optimises the document-topic prior only (MALLET also
  optimises beta).
- "Inference method" selector in Advanced settings. The variational
  method (scikit-learn), Lemmata's only method before this release,
  remains available. It does not by itself reproduce earlier results:
  vocabulary pruning (P047), clitic handling (P049), early stopping and
  the new defaults also change them. To reproduce an earlier result
  exactly, use the release that produced it (archived on Zenodo).
- Method, iterations used and priors in the results caption,
  `metrics.json` and the environment report (with the tomotopy version).
- Gibbs runs report how much the log-likelihood per word changed in the
  second half of the run (a straight-line fit over the values recorded
  every 10 iterations), in the results and in `metrics.json`. They get no
  converged/not-converged verdict: with MALLET's defaults the
  log-likelihood still rises slowly at 1000 iterations (0.3–1.2% over
  iterations 500–1000 in 31 of 32 runs of the validation study), so a
  fixed threshold would either warn on nearly every run or miss the rise.
- "Check topic stability" in the Overview tab (P046). The model is fitted
  10 times with seeds that follow the user's seed, and each topic shows in
  how many runs a topic sharing at least 5 of its top 9 words appears; the
  median over topics (R_n) is given for 1 to 9 shared words. The measure
  and the 10 runs follow Agrawal, Fu and Menzies (2018, *Information and
  Software Technology* 98: 74–88); runs differ only in the seed, as in
  Rieger et al. (2024, *PeerJ Computer Science* 10: e2279).
- The Document-Term Matrix box reports how many terms were removed as
  rare and as common, their share of the vocabulary and of all word
  occurrences, and any documents left with no words (P047). The same
  figures are in `metrics.json`.

### Changed
- The reproducibility statement (README, CITATION.cff, the website and the
  seed's help text) adds the processor type: the same data, settings,
  seed and package versions gave C_v 0.4757 on arm64 and 0.4875 on an
  x86_64 server with AVX-512, because Gibbs sampling results depend on
  the processor (P063). CITATION.cff no longer uses the term "vibe
  coding", which the README dropped earlier (P063).
- Python 3.11 or later is required; `pyproject.toml` said 3.10, but
  streamlit 1.66 (P057) needs 3.11. CI now runs the tests on Python
  3.11, 3.12 and 3.13 (P062).
- The coherence sweep chart labels its highest point "Highest C_v: k=…"
  instead of "Best: k=…", as the text below the chart already did (P062).
- README, CITATION.cff and "How to cite" give Zenodo's concept DOI
  (10.5281/zenodo.19391729), which resolves to the latest version,
  instead of the DOI of v0.1.0, and https://lda.lemmata.app, where the
  app runs, as its address (P055).
- Vocabulary pruning follows the standard that Maier et al. (2020,
  *Computational Communication Research* 2: 139–152) report for topic
  models in the social sciences: terms in fewer than 0.5% or in more than 99% of the documents
  are removed (P047). The earlier thresholds (decision 25: at least 1 to
  10 documents and at most 95% to 75% of them, by corpus size) had no
  source. Both thresholds are set as percentages under Advanced; the
  "Auto-adjust by corpus size" checkbox is gone, since shares of the
  documents already follow the corpus size.
- The Language help text says what spaCy's reported lemma accuracy
  (97.15% for Italian) was measured on, and gives the authors'
  measurement on older literary Italian: about 87% of nouns, proper
  nouns and adjectives received the correct lemma in Manzoni's *I
  promessi sposi* (1840) and about 76% in Dante's *Commedia* (UD gold
  standards, CoNLL 2018 evaluation script) (P047).
- Default number of topics raised from 5 to 10, the default of MALLET and
  scikit-learn (P046). The help text says that no number is right for
  every corpus.
- The coherence sweep ("Compare numbers of topics", formerly "Find
  optimal number of topics") no longer announces an optimal number. It
  reports where C_v is highest and asks the user to compare topics,
  because automated coherence does not reliably agree with human
  judgements (Hoyle et al. 2021; Chang et al. 2009) (P046).
- The coherence box no longer labels C_v as Good, Moderate or Low (cut-offs
  0.5 and 0.3, decision 41). The cut-offs had no source; the box now
  explains what C_v measures (P046, wording P048).
- Topic count upper limit raised from 15 to 30.
- Chunk size minimum lowered from 300 to 200 words, so that a single file
  can be split into documents of the length Cooper et al. (2021) used for
  the Decameron (P048). Chunks still end at sentence boundaries.
- Help texts for chunk size, words per topic, part-of-speech filter,
  custom stopwords and random seed now say what each setting does and on
  what the default rests, with sources (P048).
- Variational method: perplexity is checked every 10 iterations and
  fitting stops once it improves by less than 0.1 (scikit-learn's own
  criterion). A fit that reaches the iteration limit is identical to
  earlier versions; a fit that converges earlier now stops there.
- Topic Map numbers topics in the same order as the topic list
  (by prevalence).

### Fixed
- When the topic count was lowered to fit a small corpus, the ZIP file
  name, `analysis_results.json`, `environment.json` and the PDF's
  parameter table still gave the requested count. They now give the
  count the model was fitted with, and the requested one as
  `n_topics_requested` (P062).
- The file uploader allowed 100 MB per file while the app's limit is
  50 MB; both now say 50 MB (P059).
- No language mismatch was reported after a successful run: the early
  check (P022) was shown only when the analysis failed, and the check
  after preprocessing did not fire when a wrong language was selected.
  The texts are now also compared with every supported language's
  stop-word list, so Spanish text run as Italian is caught too, and the
  warning is shown above the results (P054).
- The Topic Map (pyLDAvis) draws at about 1,210 px, wider than the main
  column, so its right-hand panel (term bars and relevance slider) was cut
  off. The in-app map is now scaled to the column width, down to 60%;
  below that the frame scrolls (P051).
- spaCy gives some forms with clitics a lemma of several words ("farmi"
  -> "fare mi"). The stoplists were checked against the whole lemma, so
  parts such as "mi", "si" and "ne" reached the model. Each part is now
  checked (P049).
- C_v was computed on at most 20 words per topic (gensim's default) even
  when more were shown, and the coherence sweep always used 10 words. Both
  now use every word shown (P048).
- The convergence warning appeared on every run, converged or not: it
  only tested whether the iteration limit had been reached.
- The preprocessing summary subtracted tokens on both stopword lists
  twice, so "After stopwords" could be smaller than "Final lemmas"; the
  "Stopwords removed" total had the same double count. Each token is now
  counted once and the overlap is shown.
- The Topic Map never showed pyLDAvis with pyLDAvis 3.4 or later
  (`pyLDAvis.sklearn` was removed; its default PCoA also fails to
  serialise with numpy 2), so the PCA fallback was always used. It now
  uses `pyLDAvis.prepare` with metric MDS.
- A variational fit that stopped early reported one iteration too few:
  scikit-learn's `n_iter_` does not count the iteration whose perplexity
  check stopped the fit.
- The app's GitHub links (About, bug report, footer, sample data) pointed
  to a repository address that does not exist; they now point to
  github.com/oguzkoran-max/lemmata.
- "How to cite" in the app cited an article in *Digital Scholarship in
  the Humanities* that has not been published, with the authors in the
  wrong order. It now cites the software (Zenodo DOI), as README and
  CITATION.cff do. The About text and `pyproject.toml` list the authors
  as Koran, Yücesan, Cangır.

### Security
- DOCX, ODT and EPUB uploads are ZIP containers, so the 50 MB upload limit
  only bounded their compressed size. Archives that expand beyond 200 MB
  (or 40 MB of XML/HTML) are now rejected before parsing, and parsed
  uploads are cached instead of being parsed again on every interaction
  (P050; committed on main as 801fe1e under the title P045). The cache
  is kept per browser session and cleared when the session ends (P057).

### Known issues
- pyLDAvis passes a scikit-learn MDS parameter scheduled for removal in
  scikit-learn 1.10; with that version the map falls back to the PCA chart.
- tomotopy 0.14.0 raises `IndexError` when indexing `model.docs` beyond
  the first document; Lemmata iterates instead.
- Lemmatisation still uses modern-language spaCy models; historical
  forms may receive wrong lemmas (see the Language help text for the
  measured accuracy on older Italian).

## [0.2.0] — 2026-05-17

Documentation release (GitHub release "Full prompt log archive
(P001–P041) + 200 architectural decisions"). The application code is
that of v0.1.0, and the app still reports v0.1.0. Archived on Zenodo
(10.5281/zenodo.20258842).

## [0.1.0] — 2026-04-02

### Core Platform
- 6-module architecture: config, preprocessing, modelling, file_io, visualisation, app
- 5 language support (Italian, English, French, German, Spanish) via spaCy
- 7 analysis tabs: Overview, Topics, Topic Map, Heatmap, Distribution, Preprocessing, Export
- scikit-learn LDA with Gensim C_v coherence scoring
- Deterministic analysis with configurable random seed (default: 42)

### Text Processing
- 5 input formats: TXT, PDF, DOCX, ODT, EPUB
- Automatic chunking with sentence boundary respect
- POS filtering with presets (Content words, Content+verbs, All open, Custom)
- Custom stopword support
- Full preprocessing trace (summary, per-document, token-level detail)
- Language mismatch detection via stop-word recognition rate

### Visualization
- Topic bar charts and word clouds
- Topic Map (PCA scatter with bubble size)
- Document-topic heatmap (viridis)
- Topic distribution (matplotlib stacked bars)
- Diachronic view (topic weight trends with file boundaries)
- Top lemmas frequency chart (pre-LDA)
- Coherence sweep chart (optimal topic finder, k=2-15)

### Export
- Complete ZIP archive (CSV matrices, JSON, charts, environment info)
- PDF report (cover, parameters, topics, heatmap, excerpts)
- PNG 300 DPI and SVG chart exports
- Individual file downloads per tab

### User Experience
- Welcome screen with 3-step guide and "What is topic modeling?" explainer
- Topic label editing with propagation to all tabs and exports
- File preview (size, word count, first 200 characters)
- Duplicate file detection (filename + content fingerprint)
- Estimated analysis time display
- "What to do next?" guidance after analysis
- Topic interpretation guide in Topics tab
- Chunk size help text
- Convergence warning when model does not converge
- Per-file chunk count distribution in Preprocessing tab

### Safeguards
- Crash recovery with user-friendly error messages
- Topic-document safeguard (dynamic slider cap at n_docs/2)
- Imbalanced corpus warning (10x+ file size difference)
- Chunk imbalance note (3x+ difference)
- Empty file handling (skip + warning)
- Copyright notice and privacy note

### Infrastructure
- Deployed on Streamlit Cloud
- Landing page at lemmata.app (GitHub Pages)
- GitHub Actions CI (162 tests, pytest)
- UptimeRobot monitoring (landing page + app)
- OpenGraph and Twitter Card meta tags
- Custom favicon (teal lambda)
- Custom 404 page
- Scroll animations on landing page
- Powered By technology band
- 38 prompt logs documenting development process

### Development
- Built entirely through human-LLM dialogue (vibe coding methodology)
- 39 numbered prompts (P001-P039)
- 162 automated tests including determinism verification
- MIT License
