"""Unit tests: text cleaning shared by training and serving."""
import pytest

from src.preprocessing import TextCleaner, clean_for_classical, clean_for_transformer

pytestmark = pytest.mark.req("NFR-04")


def test_transformer_cleaning_removes_markup_only():
    text = "Great tea!<br /><br />See http://example.com &amp; more"
    assert clean_for_transformer(text) == "Great tea! See more"


def test_classical_cleaning_lowercases_and_lemmatises():
    assert clean_for_classical("The Treats were LOVED by dogs") == "treat loved dog"


@pytest.mark.parametrize("text, kept", [("I don't like it", "not"), ("no flavour", "no"),
                                        ("never again", "never"), ("good but small", "but")])
def test_negation_and_contrast_words_are_kept(text, kept):
    assert kept in clean_for_classical(text).split()


def test_contractions_become_not():
    assert clean_for_classical("wasn't good") == "not good"


def test_digits_punctuation_and_stopwords_removed():
    assert clean_for_classical("It is 100% the best!!!") == "best"


def test_non_string_input_is_handled():
    assert clean_for_classical(None) == "none"
    assert clean_for_classical(123) == ""


def test_text_cleaner_is_a_stateless_pipeline_step():
    cleaner = TextCleaner()
    assert cleaner.fit(["a"]) is cleaner
    assert cleaner.transform(["Loved it", "Hated it"]) == ["loved", "hated"]
