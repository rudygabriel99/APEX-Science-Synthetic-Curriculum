# APEX-Science Synthetic Curriculum v4

NEXIOM · Bolivia · Rivne Resilience AI

**Status:** dataset proposed for organiser review; not approved for competition fine-tuning by virtue of publication. Proposed release licence: Apache-2.0 (subject to the rights holders' confirmation). This repository contains only the synthetic curriculum, its generator, tests and documentation, not the competitive solution.

## Purpose

This curriculum is intended for research into parameter-efficient fine-tuning (LoRA/QLoRA) of Qwen3.5-2B for general scientific reasoning, structured query planning, tool selection, numerical operations and evidence-aware responses. No model training is performed by the included code. The team's proposed use remains conditional on written clarification or approval by the competition organisers.

## Contents

| Split | Rows | Distinct fixture objects | Path |
|---|---:|---:|---|
| Training | 1,000 | 719 | `examples/apex_science/datasets/v4/train.json` |
| Validation | 130 | 105 | `examples/apex_science/datasets/v4/validation.json` |
| Evaluation | 130 | 105 | `examples/apex_science/datasets/v4/evaluation.json` |
| Total | 1,260 | | |

The files are JSON objects with a `rows` array, not JSONL. The original files and generator are preserved without modification. The schema version is `apex-science-curriculum/v4`, with fixed seed `73129`.

- `examples/apex_science/curriculum.py`: standard-library-only deterministic generator and validator.
- `examples/apex_science/datasets/v4/manifest.json`: original manifest with SHA-256 digests and split information.
- `tests/test_science_curriculum.py`: original test suite.
- `DATASET_CARD.md`: provenance, design and known limitations.
- `SHA256SUMS`: checksums for the release files.
- `REVIEW_REPORT.md`: checks performed on this exact snapshot.

## Reproduce and validate

From the repository root (in a standalone directory, not under a directory named `data`, `tests`, `models`, `sources` or another protected path):

```sh
python -B -m examples.apex_science.curriculum validate --input-dir examples/apex_science/datasets/v4
python -B -m examples.apex_science.curriculum generate --output-dir regenerated_v4
python -B verify_release.py --regenerated regenerated_v4
```

The generator requires no third-party Python packages, network access, GPU, model weights or external datasets. Validation and generation were verified with Python 3.13.5. The original test suite requires pytest; the reviewed version is recorded in `requirements-dev.txt`.

```sh
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests/test_science_curriculum.py
```

The generated JSON files should match the original byte-for-byte, including the manifest. `verify_release.py` checks the published release hashes and, optionally, the regenerated files. Do not convert line endings or reformat the original files.

## Licence and intended use

The proposed licence is Apache License 2.0; see `LICENSE`. Only material for which the team holds the necessary rights is intended to be released. The original generator and datasets are provided as a review snapshot. Publication is not a statement of competition approval, compliance of the entire competitive system, or measured model performance.
