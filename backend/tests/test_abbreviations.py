import pytest

from app.services.abbreviations import expand_query


@pytest.mark.parametrize("phrase, acronym", [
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
])
def test_each_phrase_adds_its_acronym(phrase, acronym):
    assert expand_query(phrase) == f"{phrase} {acronym}"


def test_case_hyphens_and_spaces_are_ignored():
    query = "AIR-Traffic    Control"

    assert expand_query(query) == f"{query} ATC"


@pytest.mark.parametrize("query", [
    "TCAS traffic collision avoidance system",
    "resolution advisory (RA)",
    "two RAs: resolution advisories",
])
def test_present_acronym_is_not_added(query):
    assert expand_query(query) == query


def test_same_acronym_is_added_once():
    query = "resolution advisory then resolution advisories"

    assert expand_query(query) == f"{query} RA"


@pytest.mark.parametrize("query", ["", "bird strike", "RA antenna icing", "TCAS"])
def test_other_queries_are_unchanged(query):
    assert expand_query(query) == query
