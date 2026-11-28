import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from examples.apex_science import curriculum


@pytest.fixture(scope="module")
def generated_corpus():
    return curriculum.generate_corpus()


def _row_for(dataset, family, ordinal):
    return next(
        row for row in dataset["rows"]
        if row["family"] == family and row["ordinal"] == ordinal
    )


def test_exact_split_counts_and_family_coverage(generated_corpus):
    corpus = generated_corpus

    assert len(corpus["train"]["rows"]) == 1000
    assert len(corpus["validation"]["rows"]) == 130
    assert len(corpus["evaluation"]["rows"]) == 130
    for dataset in corpus.values():
        assert dataset["families"] == list(curriculum.FAMILIES)
        counts = Counter(row["family"] for row in dataset["rows"])
        assert set(counts) == set(curriculum.FAMILIES)
        assert len(counts) == 13


def test_generation_is_reproducible_as_data_and_json(generated_corpus):
    second = curriculum.generate_corpus()

    assert generated_corpus == second
    for split in curriculum.SPLITS:
        first_json = json.dumps(generated_corpus[split], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        second_json = json.dumps(second[split], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        assert first_json == second_json


def test_sft_prompts_targets_and_template_ids_are_split_disjoint(generated_corpus):
    canonical_prompts = {}
    template_sets = {}
    for split, dataset in generated_corpus.items():
        canonical_prompts[split] = set()
        template_sets[split] = set()
        for row in dataset["rows"]:
            assert row["prompt"] == row["user_input"] == row["messages"][0]["content"]
            fixture_json = row["prompt"].split(curriculum.PROMPT_FIXTURE_MARKER, 1)[1]
            assert json.loads(fixture_json) == row["fixture"]
            assert json.loads(row["messages"][1]["content"]) == row["target"]
            expected_target = {
                "operation": row["operation"],
                "result": row["solution"],
                "evidence": row["evidence"],
            }
            if row["family"] == "sql_queryir":
                expected_target["query_ir"] = row["fixture"]["query_ir"]
            assert row["target"] == expected_target
            assert row["template_id"] == curriculum.template_id_for(split, row["family"])
            canonical_prompts[split].add(curriculum.canonicalize_prompt(row["prompt"]))
            template_sets[split].add(row["template_id"])
        assert len(canonical_prompts[split]) == len(curriculum.FAMILIES)

    for left, right in (("train", "validation"), ("train", "evaluation"), ("validation", "evaluation")):
        assert canonical_prompts[left].isdisjoint(canonical_prompts[right])
        assert template_sets[left].isdisjoint(template_sets[right])


def test_every_row_has_provenance_resolvable_evidence_and_recomputed_target(generated_corpus):
    for dataset in generated_corpus.values():
        for row in dataset["rows"]:
            assert row["provenance"] == {
                "kind": "synthetic",
                "generator": curriculum.SCHEMA_VERSION,
                "seed": curriculum.SEED,
                "source_refs": [],
            }
            assert row["operation"]["name"] == curriculum.OPERATION_NAMES[row["family"]]
            assert curriculum.solve(row["family"], row["fixture"], row["operation"]) == row["solution"]
            assert row["evidence"]
            for evidence in row["evidence"]:
                assert evidence["fixture"] == "fixture"
                curriculum.resolve_evidence(row["fixture"], evidence["pointer"])


def test_ifc_family_parses_step_and_cites_lines_and_entities(generated_corpus):
    row = _row_for(generated_corpus["train"], "ifc_properties", 1)
    fixture = row["fixture"]

    assert fixture["step_lines"][0] == "ISO-10303-21;"
    assert "DATA;" in fixture["step_lines"]
    assert "END-ISO-10303-21;" == fixture["step_lines"][-1]
    n = curriculum.SEED + curriculum.FAMILY_INDEX["ifc_properties"] * 37 + 5
    assert row["solution"] == (n + 10) + (n + 15)
    assert {item["entity_type"] for item in row["evidence"]} == {
        "IFCSPACE", "IFCQUANTITYAREA", "IFCELEMENTQUANTITY", "IFCRELDEFINESBYPROPERTIES"
    }
    for item in row["evidence"]:
        line_text = curriculum.resolve_evidence(fixture, item["pointer"])
        assert item["line"] == int(item["pointer"].rsplit("/", 1)[1]) + 1
        assert re.search(rf"{re.escape(item['entity_id'])}={item['entity_type']}\(", line_text)


def test_boundary_variations_cover_medians_calendars_claims_and_dates(generated_corpus):
    for split, dataset in generated_corpus.items():
        odd_median = _row_for(dataset, "math_statistics", 1)
        even_median = _row_for(dataset, "math_statistics", 2)
        assert len(odd_median["fixture"]["samples"]) == 5
        assert len(even_median["fixture"]["samples"]) == 4
        assert curriculum.solve("math_statistics", odd_median["fixture"], odd_median["operation"]) == sorted(
            odd_median["fixture"]["samples"]
        )[2]
        assert curriculum.solve("math_statistics", even_median["fixture"], even_median["operation"]) == sum(
            sorted(even_median["fixture"]["samples"])[1:3]
        ) / 2

        removed_calendar = _row_for(dataset, "gtfs_calendar", 1)["fixture"]["calendar"]
        plain_calendar = _row_for(dataset, "gtfs_calendar", 2)["fixture"]["calendar"]
        added_calendar = _row_for(dataset, "gtfs_calendar", 3)["fixture"]["calendar"]
        assert removed_calendar["removed_dates"] and not removed_calendar["added_dates"]
        assert not plain_calendar["removed_dates"] and not plain_calendar["added_dates"]
        assert added_calendar["added_dates"] and not added_calendar["removed_dates"]

        conflict = _row_for(dataset, "contradictions", 1)
        consistent = _row_for(dataset, "contradictions", 2)
        assert conflict["solution"]["status"] == "conflict"
        assert consistent["solution"]["status"] == "consistent"

        leap_day = _row_for(dataset, "dates_units", 1)
        zero_interval = _row_for(dataset, "dates_units", 2)
        month_boundary = _row_for(dataset, "dates_units", 4)
        assert leap_day["solution"]["elapsed_days"] == 1
        assert leap_day["fixture"]["period"]["end_date"] == "2032-02-29"
        assert zero_interval["solution"]["elapsed_days"] == 0
        assert month_boundary["solution"]["elapsed_days"] == 31
        assert zero_interval["solution"]["distance_km"] % 1 == 0.25


def test_solver_and_validator_reject_sft_fixture_and_evidence_tampering():
    row = curriculum.generate_dataset("train")["rows"][0]

    changed_solution = copy.deepcopy(row)
    changed_solution["solution"]["north"] += 1
    with pytest.raises(ValueError, match="Solution mismatch"):
        curriculum.validate_row(changed_solution)

    changed_prompt = copy.deepcopy(row)
    changed_prompt["prompt"] += " altered"
    with pytest.raises(ValueError):
        curriculum.validate_row(changed_prompt)

    changed_fixture = copy.deepcopy(row)
    changed_fixture["fixture"]["rows"][0]["value"] += 1
    with pytest.raises(ValueError, match="Solution mismatch"):
        curriculum.validate_row(changed_fixture)

    changed_fixture_and_solution = copy.deepcopy(row)
    changed_fixture_and_solution["fixture"]["rows"][0]["value"] += 1
    changed_fixture_and_solution["solution"] = curriculum.solve(
        changed_fixture_and_solution["family"],
        changed_fixture_and_solution["fixture"],
        changed_fixture_and_solution["operation"],
    )
    changed_fixture_and_solution["target"]["result"] = changed_fixture_and_solution["solution"]
    changed_fixture_and_solution["messages"][1]["content"] = json.dumps(
        changed_fixture_and_solution["target"],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    with pytest.raises(ValueError, match="Canonical row integrity mismatch"):
        curriculum.validate_row(changed_fixture_and_solution)

    changed_evidence = copy.deepcopy(row)
    changed_evidence["evidence"][0]["pointer"] = "/missing/value"
    with pytest.raises(ValueError, match="Unresolvable evidence pointer"):
        curriculum.validate_row(changed_evidence)


def test_dataset_validator_rejects_row_reordering():
    dataset = curriculum.generate_dataset("validation")
    dataset["rows"][0], dataset["rows"][1] = dataset["rows"][1], dataset["rows"][0]

    with pytest.raises(ValueError, match="canonical family counts and ordering"):
        curriculum.validate_dataset(dataset)


def test_cli_writes_reproducible_split_files_and_hash_manifest(tmp_path, capsys):
    result = curriculum.main(["generate", "--output-dir", str(tmp_path)])

    assert result == 0
    assert {path.name for path in tmp_path.iterdir()} == {
        "train.json",
        "validation.json",
        "evaluation.json",
        "manifest.json",
    }
    loaded = curriculum.load_corpus(tmp_path)
    assert [len(loaded[split]["rows"]) for split in curriculum.SPLITS] == [1000, 130, 130]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["canonical_prompt_wording_disjoint"] is True
    assert "no family-held-out evaluation is claimed" in manifest["family_coverage"]
    assert set(manifest["sha256"]) == {"train.json", "validation.json", "evaluation.json", "curriculum.py"}
    for name, digest in manifest["sha256"].items():
        path = Path(curriculum.__file__) if name == "curriculum.py" else tmp_path / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert json.loads(capsys.readouterr().out)["family_count"] == 13

    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert curriculum.main(["generate", "--output-dir", str(tmp_path)]) == 0
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_corpus_io_guards_protected_paths_and_preserves_changed_snapshots(tmp_path):
    with pytest.raises(ValueError, match="protected competitive-data"):
        curriculum.write_corpus(tmp_path / "Test" / "derived")
    with pytest.raises(ValueError, match="protected competitive-data"):
        curriculum.load_corpus(tmp_path / "sources" / "restricted")

    output = tmp_path / "safe-corpus"
    corpus = curriculum.generate_corpus()
    curriculum.write_corpus(output, corpus)
    (output / "train.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        curriculum.write_corpus(output, corpus)
