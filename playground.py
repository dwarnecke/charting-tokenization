__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class NoteCountSummary:
    """Store counting outputs for the NOTEEVENTS dataset.

    :param total_rows: Number of parsed CSV records.
    :param unique_row_ids: Number of distinct values seen in the identifier column.
    :param missing_row_id_rows: Number of records with a missing identifier.
    """

    total_rows: int
    unique_row_ids: int
    missing_row_id_rows: int


def resolve_noteevents_path(explicit_path: str | None = None) -> Path:
    """Resolve the NOTEEVENTS CSV path.

    :param explicit_path: Optional user-provided CSV path.
    :return: Resolved filesystem path.
    """

    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    return (Path(__file__).resolve().parent / "data" / "NOTEEVENTS.csv").resolve()


def count_separate_notes(
    csv_path: Path,
    note_id_column: str = "ROW_ID",
    chunksize: int = 200_000,
) -> NoteCountSummary:
    """Count separate notes with pandas record parsing and identifier values.
    
    :param csv_path: Path to the NOTEEVENTS CSV file.
    :param note_id_column: Column used as the note identifier.
    :param chunksize: Number of rows per chunk for streaming-style processing.
    :return: Summary with row and identifier counts.
    """

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    total_rows = 0
    missing_row_id_rows = 0
    unique_note_ids: set[str] = set()

    # Header validation is done separately for clearer error messages before we
    # begin the more expensive chunked pass through a multi-GB file.
    header_frame = pd.read_csv(csv_path, nrows=0)
    available_columns = list(header_frame.columns)
    if note_id_column not in available_columns:
        raise ValueError(
            f"Expected identifier column '{note_id_column}' not found. "
            f"Available columns: {available_columns}"
        )

    # Chunking limits peak memory while still letting pandas parse multiline CSV
    # fields correctly according to quote rules.
    for chunk in pd.read_csv(
        csv_path,
        usecols=[note_id_column],
        dtype="string",
        chunksize=chunksize,
        keep_default_na=False,
        na_filter=False,
        low_memory=False,
    ):
        total_rows += len(chunk)
        id_series = chunk[note_id_column].fillna("").str.strip()

        present_ids = id_series[id_series != ""]
        missing_row_id_rows += len(id_series) - len(present_ids)
        unique_note_ids.update(present_ids.tolist())

    return NoteCountSummary(
        total_rows=total_rows,
        unique_row_ids=len(unique_note_ids),
        missing_row_id_rows=missing_row_id_rows,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser.

    :return: Configured argument parser.
    """

    parser = argparse.ArgumentParser(
        description="Count separate notes in NOTEEVENTS.csv via CSV record parsing."
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional path to NOTEEVENTS.csv (defaults to ./data/NOTEEVENTS.csv).",
    )
    parser.add_argument(
        "--id-column",
        default="ROW_ID",
        help="Identifier column used to define a separate note (default: ROW_ID).",
    )
    parser.add_argument(
        "--chunksize",
        default=200_000,
        type=int,
        help="Rows to process per pandas chunk (default: 200000).",
    )
    return parser


def main() -> int:
    """Run the note-counting command-line workflow.

    :return: Process exit code.
    """

    parser = build_argument_parser()
    args = parser.parse_args()

    csv_path = resolve_noteevents_path(args.path)
    summary = count_separate_notes(
        csv_path=csv_path,
        note_id_column=args.id_column,
        chunksize=args.chunksize,
    )

    # Showing both values is useful for quick sanity checks in large datasets.
    print(f"CSV path: {csv_path}")
    print(f"Total CSV records: {summary.total_rows}")
    print(f"Unique {args.id_column} values (separate notes): {summary.unique_row_ids}")
    print(f"Rows missing {args.id_column}: {summary.missing_row_id_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
