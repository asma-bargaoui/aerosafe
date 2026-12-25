import pytest

from app.services.fusion import rrf


def test_chunk_in_both_lists_comes_first():
    result = rrf([["A", "B"], ["C", "D", "A"]])

    assert result[0][0] == "A"
    assert result[0][1] == pytest.approx(1 / 61 + 1 / 63)


def test_chunk_in_one_list_gets_one_contribution():
    scores = dict(rrf([["A", "B"], ["C", "D", "A"]]))

    assert scores["B"] == pytest.approx(1 / 62)


def test_two_average_ranks_beat_one_first_place():
    first = ["X"] + [f"a{i}" for i in range(2, 10)] + ["Y"]  # X rang 1, Y rang 10
    second = [f"b{i}" for i in range(1, 10)] + ["Y"]  # Y rang 10

    ids = [chunk_id for chunk_id, _ in rrf([first, second])]

    assert ids.index("Y") < ids.index("X")


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_empty_lists_give_empty_result(rankings):
    assert rrf(rankings) == []


def test_tie_is_sorted_by_chunk_id():
    result = rrf([["B"], ["A"]])

    assert [chunk_id for chunk_id, _ in result] == ["A", "B"]
    assert result[0][1] == result[1][1]


def test_tie_does_not_depend_on_list_order():
    # A et B ont les rangs 1, 2 et 7, mais pas dans les memes listes.
    rankings = [
        ["A", "B"],
        ["p", "A", "q", "r", "s", "t", "B"],
        ["B", "u", "v", "w", "x", "y", "A"],
    ]

    result = rrf(rankings)

    assert [chunk_id for chunk_id, _ in result[:2]] == ["A", "B"]
    assert result[0][1] == result[1][1]


def test_k_changes_scores():
    assert rrf([["A"]], k=60)[0][1] == pytest.approx(1 / 61)
    assert rrf([["A"]], k=1)[0][1] == pytest.approx(1 / 2)
