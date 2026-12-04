import pytest

from jdclf.labels import label_from_title, label_with_keyword
from jdclf.text import clean_text


@pytest.mark.parametrize("title,expected", [
    ("Graduate Software Engineer", "software_engineering"),
    ("Junior Full-Stack Developer", "software_engineering"),
    ("Machine Learning Graduate", "ai_ml"),
    ("RPA Developer", "ai_ml"),
    ("QA Automation Engineer", "qa_test"),
    ("Junior Test Analyst", "qa_test"),
    ("Junior BI Analyst", "data_bi"),
    ("Data Insights Analyst", "data_bi"),
    ("IT Service Desk Analyst", "it_support"),
    ("1st Line Support Engineer", "it_support"),
    ("Graduate Site Reliability Engineer", "devops_cloud"),
    ("Junior Business Analyst", None),
    ("Customer Support Specialist", None),
])
def test_label_from_title(title, expected):
    assert label_from_title(title) == expected


def test_keyword_cross_check():
    # A bare "AI" in the title does not override the source keyword.
    assert label_with_keyword("Java Developer (US AI Product)", "Java") == "software_engineering"
    # A strong ML title does.
    assert label_with_keyword("Senior ML Engineer", "Python") == "ai_ml"
    # Data Science keyword with an analyst title is a data role.
    assert label_with_keyword("Data Analyst", "Data Science") == "data_bi"
    # Disagreement is dropped as ambiguous.
    assert label_with_keyword("DevOps Engineer", "Java") is None
    # Djinni "Support" without an IT title is customer support, so dropped.
    assert label_with_keyword("Support Team Lead", "Support") is None


def test_clean_text():
    raw = "*Requirements*\r\n\r\nEmail jobs@example.com or see https://example.com/apply   now"
    assert clean_text(raw) == "Requirements Email or see now"
    assert clean_text(None) == ""
    assert len(clean_text("a" * 20000)) == 8000
