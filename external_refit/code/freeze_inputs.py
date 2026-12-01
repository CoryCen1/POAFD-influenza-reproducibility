"""Freeze the two source series from the audited, review-only release."""

import argparse
import csv
from collections import Counter
from datetime import date
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

MEMBER = "external/WHO_Mexico_Canada/actual_retained_inputs.csv"
SUMMARY = "external/external_summary.csv"
TEST_YEARS = {"Mexico": 2019, "Canada": 2025}
FOLD_SIZES = {
    "Mexico": {"warmup": 52, "train": 720, "validation": 52, "test": 52},
    "Canada": {"warmup": 52, "train": 970, "validation": 52, "test": 52},
}
COLUMNS = ("country", "index_in_country", "year", "week", "week_start", "value_fraction", "split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Private directory for the frozen inputs and provenance")
    args = parser.parse_args()
    archive_digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()

    with ZipFile(args.archive) as archive:
        with TextIOWrapper(archive.open(MEMBER), encoding="utf-8-sig", newline="") as stream:
            source = list(csv.DictReader(stream))
        summary = archive.read(SUMMARY)

    rows = []
    audit = {}
    for country, test_year in TEST_YEARS.items():
        part = sorted(
            (row for row in source if row["country"] == country),
            key=lambda row: int(row["index_in_df"]),
        )
        previous = None
        counts = Counter()
        windows = {"train": 0, "validation": 0, "test": 0}
        stops = {}
        dates = [date.fromisoformat(row["week_start"]) for row in part]
        for index, (row, current) in enumerate(zip(part, dates)):
            assert index == int(row["index_in_df"]), (country, index, row)
            assert previous is None or current > previous, (country, previous, current)
            previous = current
            year, week = int(row["source_year"]), int(row["source_week"])
            assert 0 <= float(row["value_fraction"]) <= 1, (country, year, week)
            if index < 52:
                split = "warmup"
            elif year < test_year - 1:
                split = "train"
            elif year == test_year - 1:
                split = "validation"
            elif year == test_year:
                split = "test"
            else:
                raise ValueError((country, year, week))
            assert row["designated_target_split"] == (
                "history_only" if split == "warmup" else split
            ), (country, index, split, row["designated_target_split"])
            counts[split] += 1
            stops.setdefault(split, [f"{year}W{week:02d}", None])[1] = f"{year}W{week:02d}"
            if index >= 52:
                day_steps = ((dates[j + 1] - dates[j]).days for j in range(index - 52, index))
                windows[split] += all(step == 7 for step in day_steps)
            rows.append(dict(zip(COLUMNS, (country, index, year, week, current.isoformat(), row["value_fraction"], split))))
        assert dict(counts) == FOLD_SIZES[country], (country, counts)
        assert windows["test"] == 52 and windows["validation"] == 52
        assert [row["week"] for row in rows if row["country"] == country and row["split"] == "test"] == list(range(1, 53))
        audit[country] = {
            "row_counts": counts,
            "target_boundaries": stops,
            "uninterrupted_52_row_windows_with_target": windows,
            "upstream_sources": sorted({row["upstream_source"] for row in part}),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    input_path = args.out / "inputs.csv"
    with input_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "archived_summary.csv").open("xb") as stream:
        stream.write(summary)
    with (args.out / "input_audit.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "archive_name": args.archive.name,
            "archive_sha256": archive_digest,
            "archive_csv_member": MEMBER,
            "frozen_csv_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "scope": "Mexico and Canada WHO FluNet test positivity; one observation ahead",
            "gaps": "Kept available observations in order, without insertion or interpolation",
            "canada_transition": "2019-12-30, NOTDEFINED to NONSENTINEL",
            "countries": audit,
        }, stream, indent=2)
        stream.write("\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
