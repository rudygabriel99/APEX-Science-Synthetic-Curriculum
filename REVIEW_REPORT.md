# Snapshot verification — 28 November 2026

Review of the six files supplied in `APEX_SCIENCE_V4_REVIEW_20261128-183254.zip`.

| Check | Observed result |
|---|---|
| ZIP CRC | Pass |
| Original manifest digests (generator and three split files) | 4/4 match |
| Corpus validation | Pass |
| Clean regeneration in a standalone temporary directory | All four JSON files byte-identical (three splits plus original manifest) |
| Included pytest tests | 10 passed |
| Row IDs | 1,260 unique |
| Provenance | 1,260 synthetic rows with empty source reference lists |
| External runtime dependencies for generator | None (Python standard library) |
| Fine-tuning during this review | None |

Environment: Python 3.13.5, pytest 9.0.2. The initial validation in `/mnt/data` was deliberately rejected by the generator's protected-path guard (`data`); validation and regeneration succeeded without changing code after copying the six files to an isolated temporary directory. See `DATASET_CARD.md` for exact repeated fixtures and split limitations. No external competitive data was needed for these checks. This is a snapshot integrity and reproducibility review, not organiser approval or a competitive score guarantee.
