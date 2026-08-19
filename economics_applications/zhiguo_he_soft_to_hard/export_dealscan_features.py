"""Export information-span features for a local Dealscan research panel.

Input and output files stay local; do not commit proprietary text or WRDS data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from soft_to_hard_information import measure_information_span


def export_features(
    input_path: str | Path,
    output_path: str | Path,
    *,
    id_col: str = "Deal_PermID",
    text_col: str = "text",
    model_name: str | None = None,
    threshold: float = 0.45,
) -> pd.DataFrame:
    """Read a local text panel and export one row of features per deal."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)

    missing = [c for c in (id_col, text_col) if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    rows = []
    for deal_id, text in zip(df[id_col], df[text_col]):
        result = measure_information_span(
            "" if pd.isna(text) else str(text),
            threshold=threshold,
            model_name=model_name,
        )
        rows.append(
            {
                id_col: deal_id,
                "information_span": result.information_span,
                "information_precision": result.information_precision,
                "covered_dimensions": "|".join(result.covered_dimensions),
                "information_model": result.model,
            }
        )

    out = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        out.to_parquet(output_path, index=False)
    else:
        out.to_csv(output_path, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="Local CSV/parquet with deal id and text")
    parser.add_argument("output_path", help="Local CSV/parquet feature output")
    parser.add_argument("--id-col", default="Deal_PermID")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--model", default=None)
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()

    out = export_features(
        args.input_path,
        args.output_path,
        id_col=args.id_col,
        text_col=args.text_col,
        model_name=args.model,
        threshold=args.threshold,
    )
    print(out.head())
    print(f"Exported {len(out):,} rows to {args.output_path}")


if __name__ == "__main__":
    main()
