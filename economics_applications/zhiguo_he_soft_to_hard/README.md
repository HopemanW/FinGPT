# Soft-to-Hard Financial Information with Transformers (FinGPT)

This application operationalizes a recurring economic idea in Zhiguo He's research: **technology can change the set of information that is hard, standardized, transferable, and usable by competing financial intermediaries.**

It is particularly motivated by research on information span in credit markets, specialized lending, open banking, and technology-driven intermediation.

## Core economic measurement

A common NLP workflow creates one "text sentiment score." That collapses two economically distinct objects.

This extension instead produces:

### 1. Information span

\[
\eta_i =
\frac{\#\{\text{economically relevant dimensions detected}\}}
{\#\{\text{candidate dimensions}\}}
\]

This measures the **breadth** of borrower information that a machine-readable system can extract.

### 2. Information precision

Conditional on a dimension being covered, the classifier's confidence summarizes how sharply it can be measured.

The code intentionally keeps **span and precision separate** because expanding the number of transferable borrower dimensions can have a different competitive effect from improving the accuracy of an already-transferable signal.

## Dimensions

The demonstration extracts:

- operating performance,
- collateral / asset quality,
- refinancing and liquidity,
- management / organization,
- covenant / contract risk,
- industry demand.

These are illustrative and should be adapted to the empirical setting.

## Run offline

```bash
python economics_applications/zhiguo_he_soft_to_hard/soft_to_hard_information.py
```

The default mode uses a transparent lexical baseline so the example is reproducible without downloading a model.

## Run with a Transformer

```bash
python economics_applications/zhiguo_he_soft_to_hard/soft_to_hard_information.py \
  --model YOUR_HUGGINGFACE_ZERO_SHOT_MODEL
```

You can also set:

```bash
export ECON_INFORMATION_MODEL=YOUR_HUGGINGFACE_ZERO_SHOT_MODEL
```

The model is configurable intentionally: a finance-domain or locally fine-tuned checkpoint can replace a generic classifier without changing the economic measurement layer.

## Research use

For lender/borrower documents, earnings calls, loan memos, filings, or covenants:

```text
raw text
   ↓
Transformer / financial LLM
   ↓
dimension-level scores
   ↓
information span η + precision
   ↓
EconML / DoubleML / structural credit-market model
```

This creates a bridge from NLP to an economic object rather than treating an embedding as the final result.

## Extensions

1. **Pre/post technology adoption:** test whether a lender's effective information span rises after AI/software adoption.
2. **Specialist versus nonspecialist:** test whether hardening text information erodes specialist informational advantage.
3. **Open banking:** measure whether shared transaction data expands span or only precision.
4. **Organizational adaptation:** following the text-measurement spirit of work on old firms and new technologies, classify whether technology requires changes in work practices and interact that measure with firm age.
5. **Loan pricing:** feed `information_span` and `information_precision` into causal or structural models separately.

This is an **inspired application, not a replication** and does not imply author endorsement.

References:
- https://zhiguohe.net/publications/research/
- https://github.com/AI4Finance-Foundation/FinGPT
