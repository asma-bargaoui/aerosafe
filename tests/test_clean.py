import csv

from ingestion.clean import clean_reports, normalize_date, split_multi
from ingestion.columns import load_asrs, resolve_columns
from ingestion.inspect_csv import write_sample


def test_two_header_rows_are_flattened(fake_csv):
    df = load_asrs(str(fake_csv))
    assert "ACN" in df.columns
    assert "Report 1 | Narrative" in df.columns


def test_all_fields_are_resolved(fake_csv):
    mapping, missing = resolve_columns(list(load_asrs(str(fake_csv)).columns))
    assert missing == []
    assert mapping["flight_phase"] == "Aircraft 1 | Flight Phase"


def test_resolve_falls_back_on_subfield_name():
    mapping, _ = resolve_columns(["ACN", "Report | Narrative"])
    assert mapping["narrative"] == "Report | Narrative"


def test_clean_removes_bad_rows_and_counts_them(fake_csv):
    df, stats = clean_reports([load_asrs(str(fake_csv))])
    assert stats["rows_in"] == 5
    assert stats["dropped_missing_acn_or_narrative"] == 1
    assert stats["dropped_duplicate_acn"] == 1
    assert stats["dropped_narrative_under_200_chars"] == 1
    assert stats["rows_out"] == 2
    assert list(df["acn"]) == ["1000001", "1000003"]
    assert df["acn"].is_unique


def test_clean_normalizes_fields(fake_csv):
    df, stats = clean_reports([load_asrs(str(fake_csv))])
    first = df.iloc[0]
    assert first["date"] == "2021-06"
    assert first["anomaly"] == ["Conflict NMAC", "Deviation - Altitude"]
    assert first["detector"] == ["Automation Aircraft RA", "Person Flight Crew"]
    assert "\n" not in df.iloc[1]["narrative"]
    assert df.iloc[1]["aircraft"] == "Dash 8"
    assert stats["period"] == ["2021-06", "2022-12"]


def test_clean_is_deterministic(fake_csv):
    a, _ = clean_reports([load_asrs(str(fake_csv))])
    b, _ = clean_reports([load_asrs(str(fake_csv))])
    assert a.equals(b)


def test_normalize_date():
    assert normalize_date("202106") == "2021-06"
    assert normalize_date("2021-06") == "2021-06"
    assert normalize_date("2021") == "2021"
    assert normalize_date("202113") is None
    assert normalize_date(None) is None


def test_split_multi():
    assert split_multi(" A ; B;; ") == ["A", "B"]
    assert split_multi(None) == []


def test_write_sample_keeps_headers_and_multiline_narratives(fake_csv, tmp_path):
    dst = tmp_path / "sample.csv"
    assert write_sample(str(fake_csv), str(dst), 5) == 5
    with dst.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2 + 5
    assert "Second line inside quotes." in rows[-1][8]
    assert write_sample(str(fake_csv), str(tmp_path / "s2.csv"), 2) == 2
