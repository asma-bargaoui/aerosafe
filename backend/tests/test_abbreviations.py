import pytest

from app.services.abbreviations import expand_query, replace_with_acronyms


@pytest.mark.parametrize(
    "phrase, acronym",
    [
        ("resolution advisory", "RA"),
        ("resolution advisories", "RA"),
        ("traffic advisory", "TA"),
        ("near mid-air collision", "NMAC"),
        ("near midair collision", "NMAC"),
        ("ground proximity warning", "GPWS"),
        ("air traffic control", "ATC"),
        ("traffic collision avoidance system", "TCAS"),
        ("auxiliary power unit", "APU"),
        ("instrument landing system", "ILS"),
        ("flight management system", "FMS"),
        ("minimum equipment list", "MEL"),
    ],
)
def test_each_phrase_adds_its_acronym(phrase, acronym):
    assert expand_query(phrase) == f"{phrase} {acronym}"


def test_case_hyphens_and_spaces_are_ignored():
    query = "AIR-Traffic    Control"

    assert expand_query(query) == f"{query} ATC"


@pytest.mark.parametrize(
    "query",
    [
        "TCAS traffic collision avoidance system",
        "resolution advisory (RA)",
        "two RAs: resolution advisories",
    ],
)
def test_present_acronym_is_not_added(query):
    assert expand_query(query) == query


def test_same_acronym_is_added_once():
    query = "resolution advisory then resolution advisories"

    assert expand_query(query) == f"{query} RA"


@pytest.mark.parametrize("query", ["", "bird strike", "RA antenna icing", "TCAS"])
def test_other_queries_are_unchanged(query):
    assert expand_query(query) == query


@pytest.mark.parametrize(
    "query",
    [
        "air traffic controller",
        "auxiliary power united",
        "minimum equipment listing",
    ],
)
def test_longer_words_are_not_matched(query):
    assert expand_query(query) == query
    assert replace_with_acronyms(query) == query


@pytest.mark.parametrize(
    "phrase, acronym",
    [
        ("resolution advisory", "RA"),
        ("resolution advisories", "RA"),
        ("traffic advisories", "TA"),
        ("near mid-air collisions", "NMAC"),
        ("near midair collision", "NMAC"),
        ("ground proximity warnings", "GPWS"),
        ("air traffic control", "ATC"),
        ("traffic collision avoidance systems", "TCAS"),
        ("auxiliary power units", "APU"),
        ("instrument landing systems", "ILS"),
        ("flight management systems", "FMS"),
        ("minimum equipment lists", "MEL"),
    ],
)
def test_phrase_and_plural_are_replaced(phrase, acronym):
    assert replace_with_acronyms(phrase) == acronym
    assert expand_query(phrase) == f"{phrase} {acronym}"


@pytest.mark.parametrize(
    "query",
    [
        "NEAR Mid-Air   Collision",
        "near\u2013mid\u2014air collision",
    ],
)
def test_replacement_ignores_case_hyphens_and_spaces(query):
    assert replace_with_acronyms(query) == "NMAC"


def test_rest_of_the_question_is_not_modified():
    query = "Why  did the A-320 report a near mid-air collision, at FL-350?"

    assert replace_with_acronyms(query) == "Why  did the A-320 report a NMAC, at FL-350?"


@pytest.mark.parametrize(
    "query, expected",
    [
        ("resolution advisory (RA)", "RA"),
        ("Resolution Advisories (RAs) in cruise", "RA in cruise"),
        ("RA (resolution advisory)", "RA"),
    ],
)
def test_acronym_is_not_duplicated(query, expected):
    assert replace_with_acronyms(query) == expected


@pytest.mark.parametrize("query", ["", "RA during approach", "TCAS and ATC", "bird strike"])
def test_acronyms_are_never_expanded(query):
    assert replace_with_acronyms(query) == query
