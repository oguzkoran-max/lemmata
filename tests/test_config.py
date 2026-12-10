"""Tests for lemmata.config."""

from __future__ import annotations

from lemmata.config import (
    ALLOWED_EXTENSIONS,
    APP_VERSION,
    BG_MAIN,
    BG_SIDEBAR,
    CHUNK_EACH_FILE_DEFAULT,
    CHUNK_SIZE_DEFAULT,
    CHUNK_SIZE_MAX,
    CHUNK_SIZE_MIN,
    COLOR_HEATMAP,
    COLOR_PALETTE,
    COLOR_PRIMARY,
    CONCEPT_DOI,
    DEFAULT_POS_TAGS,
    ENCODING_FALLBACK_CHAIN,
    LDA_LEARNING_METHOD,
    LDA_MAX_ITER,
    LOW_TOKEN_RATIO_THRESHOLD,
    MAX_DF_DEFAULT,
    MAX_FILE_SIZE_MB,
    MAX_TOTAL_SIZE_MB,
    MIN_DF_DEFAULT,
    MIN_UNIQUE_LEMMAS_WARNING,
    MODEL_SIZE,
    NGRAM_RANGE,
    NUM_TOPICS_DEFAULT,
    NUM_TOPICS_MAX,
    NUM_TOPICS_MIN,
    POS_PRESETS,
    RANDOM_SEED,
    SUPPORTED_LANGUAGES,
    VECTORIZER_TYPE,
    VERSION_DOIS,
    WORDS_PER_TOPIC_DEFAULT,
    WORDS_PER_TOPIC_MAX,
    WORDS_PER_TOPIC_MIN,
)


class TestConstants:
    """Verify all constants exist with correct types."""

    def test_app_version_is_string(self):
        assert isinstance(APP_VERSION, str)
        assert APP_VERSION == "0.3.1"

    def test_supported_languages(self):
        assert isinstance(SUPPORTED_LANGUAGES, dict)
        assert len(SUPPORTED_LANGUAGES) == 5
        expected = {"it", "en", "de", "fr", "es"}
        assert set(SUPPORTED_LANGUAGES.keys()) == expected

    def test_spacy_model_names(self):
        for lang, model in SUPPORTED_LANGUAGES.items():
            assert isinstance(model, str)
            assert model.endswith("_sm"), f"{lang} model should be sm: {model}"
            assert lang in model or (lang == "en" and "web" in model)

    def test_chunk_size_range(self):
        assert isinstance(CHUNK_SIZE_MIN, int)
        assert isinstance(CHUNK_SIZE_MAX, int)
        assert isinstance(CHUNK_SIZE_DEFAULT, int)
        assert CHUNK_SIZE_MIN < CHUNK_SIZE_DEFAULT < CHUNK_SIZE_MAX
        # 200 since P048: the document length of Cooper et al. (2021).
        assert CHUNK_SIZE_MIN == 200
        assert CHUNK_SIZE_MAX == 3000
        assert CHUNK_SIZE_DEFAULT == 1000

    def test_chunk_each_file_ticked_by_default(self):
        # Authors' decision of 19 November 2026 (P052).
        assert CHUNK_EACH_FILE_DEFAULT is True

    def test_topic_count_range(self):
        assert NUM_TOPICS_MIN < NUM_TOPICS_DEFAULT < NUM_TOPICS_MAX
        assert NUM_TOPICS_MIN == 2
        assert NUM_TOPICS_MAX == 30  # raised from 15 in v0.3.0 (P045)

    def test_topic_count_default_is_scikit_learns(self):
        # P046: the default follows MALLET and scikit-learn, which both use 10.
        from sklearn.decomposition import LatentDirichletAllocation

        assert NUM_TOPICS_DEFAULT == 10
        assert LatentDirichletAllocation().n_components == NUM_TOPICS_DEFAULT

    def test_words_per_topic_range(self):
        assert WORDS_PER_TOPIC_MIN < WORDS_PER_TOPIC_DEFAULT < WORDS_PER_TOPIC_MAX

    def test_random_seed(self):
        assert RANDOM_SEED == 42

    def test_lda_params(self):
        assert LDA_LEARNING_METHOD == "batch"
        assert isinstance(LDA_MAX_ITER, int)
        assert LDA_MAX_ITER > 0

    def test_file_size_limits(self):
        assert isinstance(MAX_FILE_SIZE_MB, int)
        assert isinstance(MAX_TOTAL_SIZE_MB, int)
        assert MAX_FILE_SIZE_MB == 50
        assert MAX_TOTAL_SIZE_MB == 100

    def test_default_pos_tags(self):
        assert isinstance(DEFAULT_POS_TAGS, list)
        assert DEFAULT_POS_TAGS == ["NOUN", "PROPN", "ADJ"]

    def test_allowed_extensions(self):
        assert set(ALLOWED_EXTENSIONS) == {"txt", "pdf", "odt", "docx", "epub"}

    def test_color_constants(self):
        assert COLOR_PRIMARY == "#0F6E56"
        assert isinstance(COLOR_PALETTE, str)
        assert isinstance(COLOR_HEATMAP, str)
        assert BG_MAIN.startswith("#")
        assert BG_SIDEBAR.startswith("#")

    def test_future_ready_constants(self):
        assert NGRAM_RANGE == (1, 1)
        assert MODEL_SIZE == "sm"
        assert VECTORIZER_TYPE == "count"

    def test_encoding_fallback(self):
        assert isinstance(ENCODING_FALLBACK_CHAIN, list)
        assert "utf-8" in ENCODING_FALLBACK_CHAIN

    def test_thresholds(self):
        assert 0 < LOW_TOKEN_RATIO_THRESHOLD < 1
        assert isinstance(MIN_UNIQUE_LEMMAS_WARNING, int)


class TestPosPresets:
    """Verify POS preset dictionary."""

    def test_has_four_presets(self):
        assert len(POS_PRESETS) == 4

    def test_preset_names(self):
        expected = {"Content words", "Content + verbs", "All open class", "Custom"}
        assert set(POS_PRESETS.keys()) == expected

    def test_content_words_matches_default(self):
        assert POS_PRESETS["Content words"] == DEFAULT_POS_TAGS

    def test_custom_is_empty(self):
        assert POS_PRESETS["Custom"] == []

    def test_all_values_are_lists(self):
        for name, tags in POS_PRESETS.items():
            assert isinstance(tags, list), f"{name} should be a list"


class TestPruningDefaults:
    """Vocabulary pruning follows the standard in Maier et al. (2020) (P047)."""

    def test_rare_word_share(self):
        # Fewer than 0.5% of the documents.
        assert MIN_DF_DEFAULT == 0.005

    def test_common_word_share(self):
        # More than 99% of the documents.
        assert MAX_DF_DEFAULT == 0.99

    def test_both_are_proportions(self):
        # Floats, so scikit-learn reads them as shares of the documents.
        assert isinstance(MIN_DF_DEFAULT, float)
        assert isinstance(MAX_DF_DEFAULT, float)
        assert 0 < MIN_DF_DEFAULT < MAX_DF_DEFAULT < 1

    def test_corpus_size_tiers_are_gone(self):
        import lemmata.config as config

        assert not hasattr(config, "DF_THRESHOLDS")
        assert not hasattr(config, "get_df_auto")


class TestCitation:
    """Concept DOI for all versions, version DOIs only where issued (P069)."""

    def test_concept_doi(self):
        assert CONCEPT_DOI == "10.5281/zenodo.19391729"

    def test_version_doi_of_0_3_0(self):
        # Zenodo record of v0.3.0, published 2026-11-22.
        assert VERSION_DOIS["0.3.0"] == {
            "doi": "10.5281/zenodo.24442948",
            "year": 2026,
        }

    def test_version_doi_of_0_3_1(self):
        # Zenodo record of v0.3.1, published 2026-12-10 (P070).
        assert VERSION_DOIS["0.3.1"] == {
            "doi": "10.5281/zenodo.25040410",
            "year": 2026,
        }

    def test_running_version_has_its_doi(self):
        # The released app shows a citation of its own version.
        assert APP_VERSION in VERSION_DOIS

    def test_no_version_uses_the_concept_doi(self):
        assert CONCEPT_DOI not in [v["doi"] for v in VERSION_DOIS.values()]

    def test_app_takes_dois_from_config(self):
        # A DOI written into app.py would outlive the version it belongs to.
        from pathlib import Path

        import lemmata

        app_py = Path(lemmata.__file__).parent / "app.py"
        assert "zenodo." not in app_py.read_text(encoding="utf-8")


# "How to cite" texts (P069). The general citation never carries a version
# number; a version citation carries that version's own DOI and year.
_BIB_AUTHORS_TITLE = (
    "  author={Koran, O{\\u{g}}uz and Y{\\\"u}cesan, "
    "Bar{\\i}{\\c{s}} and Cang{\\i}r, Hakan},\n"
    "  title={Lemmata: A Multilingual LDA Topic Modeling Platform for "
    "Digital Humanities},\n"
)
ALL_VERSIONS_APA = (
    "Koran, O., Yücesan, B., & Cangır, H. (2026). Lemmata: A Multilingual "
    "LDA Topic Modeling Platform for Digital Humanities [Computer software]. "
    "https://doi.org/10.5281/zenodo.19391729"
)
ALL_VERSIONS_BIBTEX = (
    "@software{koran_lemmata_2026,\n"
    f"{_BIB_AUTHORS_TITLE}"
    "  year={2026},\n"
    "  doi={10.5281/zenodo.19391729},\n"
    "  url={https://lda.lemmata.app}\n"
    "}"
)
V030_APA = (
    "Koran, O., Yücesan, B., & Cangır, H. (2026). Lemmata: A Multilingual "
    "LDA Topic Modeling Platform for Digital Humanities (Version 0.3.0) "
    "[Computer software]. https://doi.org/10.5281/zenodo.24442948"
)
V030_BIBTEX = (
    "@software{koran_lemmata_2026_v030,\n"
    f"{_BIB_AUTHORS_TITLE}"
    "  version={0.3.0},\n"
    "  year={2026},\n"
    "  doi={10.5281/zenodo.24442948},\n"
    "  url={https://lda.lemmata.app}\n"
    "}"
)


def _render_how_to_cite(monkeypatch, version: str) -> tuple[list[str], list[str]]:
    """Run the app with APP_VERSION = *version*; return the citation code
    blocks and the "no version DOI" captions of the sidebar."""
    import sys
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import lemmata
    from lemmata import config

    # AppTest replaces sys.modules["__main__"]; register the current value so
    # that monkeypatch restores it and later tests are not affected.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    monkeypatch.setattr(config, "APP_VERSION", version)
    app_py = Path(lemmata.__file__).parent / "app.py"
    at = AppTest.from_file(str(app_py), default_timeout=60)
    at.run()
    assert not at.exception
    codes = [c.value for c in at.sidebar.code if "Lemmata: A Multilingual" in c.value]
    captions = [c.value for c in at.sidebar.caption if "no version DOI" in c.value]
    return codes, captions


class TestHowToCite:
    """Citations given by the app for a listed and an unlisted version."""

    def test_listed_version_texts(self):
        from lemmata.app import citation_texts

        assert citation_texts("0.3.0") == [
            ("**All versions** (the DOI resolves to the latest)",
             ALL_VERSIONS_APA, ALL_VERSIONS_BIBTEX),
            ("**Version 0.3.0**", V030_APA, V030_BIBTEX),
        ]

    def test_unlisted_version_texts(self):
        # 0.3.2 has no version DOI yet; none may be invented or borrowed.
        # When its DOI is added to VERSION_DOIS, use the next unreleased
        # version here.
        from lemmata.app import citation_texts

        assert citation_texts("0.3.2") == [
            ("**All versions** (the DOI resolves to the latest)",
             ALL_VERSIONS_APA, ALL_VERSIONS_BIBTEX),
        ]

    def test_version_year_comes_from_the_mapping(self):
        from lemmata.app import citation_texts

        mapping = {"0.4.0": {"doi": "10.0000/placeholder", "year": 2027}}
        general, version = citation_texts("0.4.0", version_dois=mapping)
        assert general[1:] == (ALL_VERSIONS_APA, ALL_VERSIONS_BIBTEX)
        assert version[1].startswith(
            "Koran, O., Yücesan, B., & Cangır, H. (2027). "
        )
        assert version[1].endswith(
            "(Version 0.4.0) [Computer software]. "
            "https://doi.org/10.0000/placeholder"
        )
        assert version[2].startswith("@software{koran_lemmata_2027_v040,\n")
        assert "  year={2027},\n  doi={10.0000/placeholder},\n" in version[2]

    def test_app_shows_listed_version(self, monkeypatch):
        codes, captions = _render_how_to_cite(monkeypatch, "0.3.0")
        assert codes == [
            ALL_VERSIONS_APA, ALL_VERSIONS_BIBTEX, V030_APA, V030_BIBTEX,
        ]
        assert captions == []

    def test_app_shows_unlisted_version(self, monkeypatch):
        codes, captions = _render_how_to_cite(monkeypatch, "0.3.2")
        assert codes == [ALL_VERSIONS_APA, ALL_VERSIONS_BIBTEX]
        assert captions == [
            "Lemmata 0.3.2 has no version DOI listed here yet. "
            "The DOI above covers all versions."
        ]
