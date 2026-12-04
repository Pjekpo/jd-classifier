"""Role-family labels and the rules that assign them from a job title.

Labels come from the job title (weak supervision). The model itself only
sees the description text, so it has to learn what each role family's
descriptions look like rather than reading the answer off the title.
"""

from __future__ import annotations

import re

ROLE_FAMILIES = [
    "software_engineering",
    "data_bi",
    "ai_ml",
    "qa_test",
    "devops_cloud",
    "it_support",
]

DISPLAY_NAMES = {
    "software_engineering": "Software engineering",
    "data_bi": "Data & BI",
    "ai_ml": "AI / ML / automation",
    "qa_test": "QA & testing",
    "devops_cloud": "DevOps & cloud",
    "it_support": "IT support & systems",
}

# Order matters: the first family whose pattern matches wins.
_TITLE_RULES: list[tuple[str, str]] = [
    ("ai_ml", r"machine learning|\bml\b|\bmlops\b|\bai\b|artificial intelligence|\bllm|\bnlp\b"
              r"|computer vision|deep learning|gen ?ai|generative|data scien|prompt engineer"),
    ("qa_test", r"\bqa\b|quality assurance|\btest(er|ing)?\b|\bsdet\b"),
    ("ai_ml", r"\brpa\b|power automate|automation (developer|engineer|specialist|consultant)"),
    ("data_bi", r"data (analyst|engineer|analytics|developer|architect)|\bbi\b|business intelligence"
                r"|power ?bi|analytics engineer|(insights?|reporting|mi) analyst|big ?data|\bdwh\b|\bdba\b"
                r"|database (administrator|developer|engineer)|sql developer|\betl\b"),
    ("it_support", r"it support|service desk|help ?desk|desktop support|technical support"
                   r"|support (engineer|analyst|technician|specialist)|(1st|2nd|3rd|first|second) line"
                   r"|it technician|it engineer|it analyst|system(s)? admin|sysadmin"
                   r"|network (engineer|administrator|technician)"),
    ("devops_cloud", r"devops|devsecops|\bsre\b|site reliability|cloud|platform engineer"
                     r"|infrastructure engineer|kubernetes|\baws\b"),
    ("software_engineering", r"software|developer|programmer|full[ -]?stack|front[ -]?end|back[ -]?end"
                             r"|\bweb\b|mobile|\bios\b|android|\.net|\bc#|\bjava\b|python|javascript"
                             r"|typescript|react|node|golang|\bphp\b|engineer"),
]
_COMPILED = [(family, re.compile(pattern, re.I)) for family, pattern in _TITLE_RULES]

# Strong AI/ML title signals. A bare "AI" (e.g. "Java Developer (US AI Product)")
# is not enough to override the source keyword.
_STRONG_AI = re.compile(
    r"machine learning|\bml\b|\bmlops\b|\bllm|\bnlp\b|computer vision|deep learning|data scien"
    r"|\bai (engineer|developer|researcher|specialist)|applied scien|gen ?ai|generative|\brpa\b",
    re.I,
)

# Djinni "Primary Keyword" -> role family (used to cross-check title labels).
KEYWORD_MAP = {
    **{k: "software_engineering" for k in [
        "JavaScript", "Java", ".NET", "Node.js", "PHP", "Python", "C++", "Android", "iOS",
        "Ruby", "Golang", "Scala", "Flutter", "Rust"]},
    "QA": "qa_test",
    "QA Automation": "qa_test",
    "DevOps": "devops_cloud",
    "Sysadmin": "it_support",
    "Support": "it_support",
    "Data Engineer": "data_bi",
    "Data Analyst": "data_bi",
    "SQL": "data_bi",
    "Data Science": "ai_ml",
}

# Titles that are tech-adjacent but outside the six families.
_EXCLUDE = re.compile(
    r"\b(sales|account (manager|executive)|recruit|marketing|designer|product (manager|owner)"
    r"|project manager|scrum master|business analyst|apprentice|teacher|lecturer|trainer"
    r"|customer (support|care|success|service)|people operations|content|annotation)\b",
    re.I,
)


def label_from_title(title: str) -> str | None:
    """Return the role family for a job title, or None if no rule applies."""
    if not title or _EXCLUDE.search(title):
        return None
    for family, pattern in _COMPILED:
        if pattern.search(title):
            return family
    return None


def label_with_keyword(title: str, keyword: str | None) -> str | None:
    """Label a row that also has a source keyword (Djinni).

    Keeps a row only when the title rule and the keyword agree, or when one
    of them is silent. AI/ML titles override the keyword (a "Python" ad for
    an ML engineer is an ML role). Disagreements are dropped as ambiguous.
    """
    if not title or _EXCLUDE.search(title):
        return None
    from_title = label_from_title(title)
    from_kw = KEYWORD_MAP.get(keyword or "")
    if from_title == "qa_test" or from_kw == "qa_test":
        return "qa_test" if from_title in ("qa_test", None) and from_kw in ("qa_test", None) else None
    if _STRONG_AI.search(title):
        return "ai_ml"
    if from_kw == "ai_ml":
        return "data_bi" if from_title == "data_bi" else "ai_ml"
    if from_title == "ai_ml":  # weak AI signal only: fall back to the keyword
        from_title = None
    if from_kw == "it_support" and from_title != "it_support":
        return None  # Djinni "Support" also covers customer support
    if from_title and from_kw:
        return from_title if from_title == from_kw else None
    return from_title or from_kw


def is_ai_role(family: str) -> bool:
    """Binary view used in the gap analysis: AI/ML/automation vs general tech."""
    return family == "ai_ml"
