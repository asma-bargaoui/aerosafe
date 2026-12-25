"""Faux export ASRS pour les tests : donnees inventees, pas de vrais rapports."""

import csv

import pytest

LONG = ("FAKE TEST REPORT. We were cleared for the approach. A traffic alert sounded. "
        "We followed the resolution advisory and climbed. ATC was informed. "
        "The rest of the flight was normal. ") * 3

HEADER_1 = ["", "Time", "Aircraft 1", "Aircraft 1", "Events", "Assessments",
            "Events", "Environment", "Report 1", "Report 1"]
HEADER_2 = ["ACN", "Date", "Make Model Name", "Flight Phase", "Anomaly",
            "Contributing Factors / Situations", "Detector",
            "Flight Conditions", "Narrative", "Synopsis"]

ROWS = [
    ["1000001", "202106", "B737-800", "Initial Approach",
     "Conflict NMAC; Deviation - Altitude", "Human Factors; Procedure",
     "Automation Aircraft RA; Person Flight Crew", "VMC",
     LONG, "FAKE synopsis: TCAS RA on approach."],
    ["1000001", "202106", "B737-800", "Initial Approach", "Conflict NMAC", "", "", "VMC",
     LONG, "Duplicate ACN, must be removed."],
    ["1000002", "2022-01", "A320", "Cruise", "", "", "", "IMC", "Too short.", "Short."],
    ["", "202201", "A320", "Cruise", "", "", "", "", LONG, "Missing ACN."],
    ["1000003", "202212", "  Dash 8  ", "Taxi", "Ground Incursion Runway", "Airport",
     "Person Air Traffic Control", "", LONG.replace("\n", " ") + "\nSecond line inside quotes.", ""],
]


@pytest.fixture
def fake_csv(tmp_path):
    path = tmp_path / "fake_asrs.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER_1)
        w.writerow(HEADER_2)
        w.writerows(ROWS)
    return path
