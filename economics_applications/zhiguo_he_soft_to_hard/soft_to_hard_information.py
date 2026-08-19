"""Turn soft financial text into structured information-span features.

Inspired by Zhiguo He's work on information span, specialized lending,
technology adoption, and the hardening/transferability of information.

The tool creates two separate measures:
    span      = how many economically relevant dimensions are machine-readable
    precision = confidence within the dimensions that are covered

This separation is important economically: broader information and more precise
information need not have the same competition effects.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np


DIMENSIONS = {
    "operating_performance": "operating performance revenue profitability cash flow",
    "collateral_asset_quality": "collateral assets liquidation value recovery tangible assets",
    "refinancing_liquidity": "liquidity refinancing rollover maturity cash short-term debt",
    "management_organization": "management organization governance employees work practices",
    "covenant_contract_risk": "covenant contract restriction waiver default trigger",
    "industry_demand": "industry demand competition customers market conditions cyclicality",
}


@dataclass
class InformationSpanResult:
    scores: Dict[str, float]
    information_span: float
    information_precision: float
    covered_dimensions: list[str]
    model: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def lexical_scores(text: str) -> Dict[str, float]:
    """Offline fallback for a fully reproducible demonstration."""
    tokens = set(re.findall(r"[a-zA-Z][a-zA-Z\-]+", text.lower()))
    scores = {}
    for dimension, description in DIMENSIONS.items():
        keywords = set(description.split())
        overlap = len(tokens & keywords)
        # Smooth into [0, 1]. This is a baseline, not an NLP benchmark.
        scores[dimension] = float(1 - np.exp(-overlap / 2))
    return scores


def transformer_scores(text: str, model_name: str) -> Dict[str, float]:
    """Use a configurable Hugging Face zero-shot classifier."""
    from transformers import pipeline

    classifier = pipeline(
        "zero-shot-classification",
        model=model_name,
    )
    labels = list(DIMENSIONS)
    hypotheses = [DIMENSIONS[label] for label in labels]
    output = classifier(
        text,
        candidate_labels=hypotheses,
        multi_label=True,
    )
    by_description = dict(zip(output["labels"], output["scores"]))
    return {
        label: float(by_description[DIMENSIONS[label]])
        for label in labels
    }


def measure_information_span(
    text: str,
    threshold: float = 0.45,
    model_name: str | None = None,
) -> InformationSpanResult:
    if model_name:
        scores = transformer_scores(text, model_name)
        model_used = model_name
    else:
        scores = lexical_scores(text)
        model_used = "offline-lexical-baseline"

    covered = [k for k, v in scores.items() if v >= threshold]
    span = len(covered) / len(DIMENSIONS)
    precision = float(np.mean([scores[k] for k in covered])) if covered else 0.0

    return InformationSpanResult(
        scores=scores,
        information_span=float(span),
        information_precision=precision,
        covered_dimensions=covered,
        model=model_used,
    )


EXAMPLE = """
The borrower reported stronger revenue and cash flow, but near-term liquidity
remains tight because a large maturity must be refinanced next year. The loan
is secured by tangible assets with estimated recovery value. The agreement
contains leverage and interest-coverage covenants. Industry demand has softened
as customer orders slowed. Management has begun a restructuring program.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default=EXAMPLE)
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("ECON_INFORMATION_MODEL"),
        help=(
            "Optional Hugging Face zero-shot classification model. "
            "If omitted, an offline lexical baseline is used."
        ),
    )
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()

    result = measure_information_span(
        args.text,
        threshold=args.threshold,
        model_name=args.model,
    )
    print(result.to_json())


if __name__ == "__main__":
    main()
