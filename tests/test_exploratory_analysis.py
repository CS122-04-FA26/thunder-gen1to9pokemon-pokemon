import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exploratory_analysis import (
    VALID_TYPES,
    assign_generation,
    build_summaries,
    load_and_clean,
)


def sample_dataframe():
    return pd.DataFrame(
        {
            "#": [1, 2, 152, 252],
            "Name": ["A", "B", "C", "D"],
            "Primary Type": ["Fire", "Water", "Grass", "Electric"],
            "Secondary Type": ["None", "None", "Poison", "None"],
            "HP": [45, 60, 70, 80],
            "Attack": [49, 62, 75, 90],
            "Defense": [49, 63, 85, 80],
            "Sp.Atk": [65, 80, 90, 95],
            "Sp.Def": [65, 80, 90, 85],
            "Speed": [45, 60, 70, 100],
            "Total": [318, 405, 480, 530],
        }
    )


def test_assign_generation_uses_expected_ranges():
    numbers = pd.Series([1, 151, 152, 251, 252, 386, 1008])
    generations = assign_generation(numbers)

    assert list(generations.astype("Int64")) == [1, 1, 2, 2, 3, 3, 9]


def test_build_summaries_contains_required_results():
    data = sample_dataframe()
    summaries = build_summaries(data)

    assert "type_summary" in summaries
    assert "variation_summary" in summaries
    assert "generation_summary" in summaries
    assert "quality_summary" in summaries

    assert "mean_total" in summaries["type_summary"].columns
    assert "entry_count" in summaries["type_summary"].columns
    assert "standard_deviation" in summaries["variation_summary"].columns
    assert "mean_total" in summaries["generation_summary"].columns


def test_type_summary_contains_only_valid_types():
    data = sample_dataframe()

    data.loc[len(data)] = [
        9999,
        "Invalid",
        "NotAType",
        "None",
        1,
        1,
        1,
        1,
        1,
        1,
        6,
    ]

    summaries = build_summaries(data)
    types_in_summary = set(summaries["type_summary"].index)

    assert "NotAType" not in types_in_summary
    assert types_in_summary.issubset(VALID_TYPES)


def test_duplicate_rows_are_removed(tmp_path):
    data = sample_dataframe()

    duplicated_data = pd.concat(
        [data, data.iloc[[0]]],
        ignore_index=True,
    )

    csv_path = tmp_path / "sample.csv"
    duplicated_data.to_csv(csv_path, index=False)

    cleaned_data = load_and_clean(csv_path)

    assert len(cleaned_data) == len(data)
    assert not cleaned_data.duplicated().any()


def test_missing_file_raises_clear_error(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        load_and_clean(missing_path)


def test_missing_required_column_raises_clear_error(tmp_path):
    data = sample_dataframe().drop(columns=["Total"])

    csv_path = tmp_path / "missing_column.csv"
    data.to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        load_and_clean(csv_path)