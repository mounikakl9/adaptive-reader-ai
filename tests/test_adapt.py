import joblib
import pytest

from adapt import (LEVEL_NAMES, chunk_sentences, count_syllables, explain_contributions, feature_row,
                   flesch_reading_ease, predict_level, summarize)

MODEL = joblib.load("model/support_level_model.joblib")


def test_syllables():
    assert count_syllables("cat") == 1
    assert count_syllables("adaptive") == 3


def test_flesch_easy_vs_hard():
    easy = "The cat sat. The dog ran. We like it."
    hard = ("Contemporary interfaces necessitate sophisticated personalisation mechanisms "
            "that accommodate heterogeneous cognitive capabilities.")
    assert flesch_reading_ease(easy) > flesch_reading_ease(hard)


def test_summary_is_shorter_and_ordered():
    text = " ".join(f"Sentence number {i} talks about adaptive interfaces and readers." for i in range(10))
    s = summarize(text, ratio=0.3)
    assert 2 <= len(s) < 10


def test_chunking_keeps_all_words():
    text = "One. Two. Three. Four. Five."
    assert " ".join(chunk_sentences(text, 2)).split() == text.split()


@pytest.mark.parametrize("row,expected", [
    (feature_row(300, 5, 0, 5), 0),
    (feature_row(130, 2, 4, 15), 2),
])
def test_personas_get_expected_level(row, expected):
    level, probs = predict_level(MODEL, row)
    assert level == expected
    assert abs(sum(probs.values()) - 1) < 1e-6


def test_explanation_has_all_features():
    assert len(explain_contributions(MODEL, feature_row(200, 3, 1, 20))) == 4
