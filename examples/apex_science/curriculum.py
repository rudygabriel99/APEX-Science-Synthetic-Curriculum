"""Deterministic synthetic curriculum for the APEX science track.

The module uses only the Python standard library. Every fixture is generated
locally from a fixed seed, every answer is computed from its fixture, and each
evidence pointer resolves inside that fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "apex-science-curriculum/v4"
SEED = 73129
FAMILIES = (
    "tabular",
    "math_statistics",
    "sql_queryir",
    "cross_source_relations",
    "gis_crs",
    "gtfs_calendar",
    "ifc_properties",
    "dates_units",
    "contradictions",
    "tool_selection",
    "evidence_locators",
    "insufficient_information",
    "invalid_plan_repair",
)
SPLITS = ("train", "validation", "evaluation")
TRAIN_ROW_COUNT = 1000
VALIDATION_ROW_COUNT = 130
EVALUATION_ROW_COUNT = 130
ROWS_PER_FAMILY = {"train": None, "validation": 10, "evaluation": 10}
SPLIT_OFFSETS = {"train": 0, "validation": 100_000, "evaluation": 200_000}
FAMILY_INDEX = {family: index for index, family in enumerate(FAMILIES)}

OPERATION_NAMES = {
    "tabular": "sum_grouped_values",
    "math_statistics": "median",
    "sql_queryir": "execute_queryir_sum",
    "cross_source_relations": "join_and_delta",
    "gis_crs": "projected_area_hectares",
    "gtfs_calendar": "count_active_service_dates",
    "ifc_properties": "sum_ifc_step_property",
    "dates_units": "elapsed_days_and_distance_km",
    "contradictions": "detect_conflicting_claims",
    "tool_selection": "select_capable_tool",
    "evidence_locators": "resolve_json_pointers",
    "insufficient_information": "identify_missing_fields",
    "invalid_plan_repair": "topological_plan_repair",
}
SPLIT_INSTRUCTIONS = {
    "train": (
        "Solve this synthetic practice item. Apply its stated operation directly to the fixture and show the supporting locators. "
        "Return only assistant JSON with the keys operation, result, and evidence."
    ),
    "validation": (
        "Treat this constructed record as a fresh validation question. Recalculate the requested operation using the fixture alone; "
        "answer with a JSON object containing operation, result, and supporting evidence pointers, with no surrounding prose."
    ),
    "evaluation": (
        "Work through this artificial evaluation case from its fixture fields. Return one JSON object with exactly operation, result, "
        "and evidence; evidence must list fixture locators that support the result, with no surrounding prose."
    ),
}
FAMILY_TASKS = {
    "tabular": "Group the table values by group and return each total.",
    "math_statistics": "Compute the median of the sample values, averaging the two middle values when the count is even.",
    "sql_queryir": (
        "Execute the bounded QueryIR filter and sum aggregation over the fixture rows. "
        "Return the validated QueryIR in query_ir and the computed sum in result."
    ),
    "cross_source_relations": "Join the two sources using the declared one-to-one key and report right-minus-left deltas.",
    "gis_crs": "Compute the projected rectangular area in hectares after checking the declared CRS metadata.",
    "gtfs_calendar": "Count active service dates inclusively, applying weekday rules and added or removed date exceptions.",
    "ifc_properties": "Parse the IFC STEP entities and sum the requested quantity for related spaces.",
    "dates_units": "Compute elapsed calendar days and convert the stated distance from metres to kilometres.",
    "contradictions": "Compare claims for the same field and unit, preserving their source IDs and values.",
    "tool_selection": "Choose the lexicographically first available tool that satisfies every requested capability.",
    "evidence_locators": "Resolve each listed JSON Pointer and return its located value.",
    "insufficient_information": "List required fields absent from the available facts and abstain if any are missing.",
    "invalid_plan_repair": "Repair the step order with a stable topological sort that respects all dependencies.",
}
PROMPT_FIXTURE_MARKER = "\n\nFixture JSON:\n"
PROTECTED_PATH_PARTS = frozenset(
    {
        "data", "datos", "models", "indices", "índices", "reports", "outputs", "checkpoint", "checkpoints",
        "test", "tests", "test.csv", "test.json", "test.jsonl", "test.md",
    }
)


def _protected_path_component(component: str) -> bool:
    normalized = component.casefold()
    if normalized in PROTECTED_PATH_PARTS:
        return True
    return normalized.startswith(
        (
            "source",
            "checkpoint",
            "testdata",
            "testsource",
            "testmaterial",
            "testquestion",
            "testanswer",
            "test_dataset",
            "test_source",
            "test_material",
            "test_question",
            "test_answer",
            "testcase",
            "test_case",
        )
    )


def _guard_synthetic_path(raw_path: str | Path, label: str) -> Path:
    resolved = Path(raw_path).expanduser().resolve(strict=False)
    if any(_protected_path_component(part) for part in resolved.parts):
        raise ValueError(f"{label} path overlaps a protected competitive-data, source, or checkpoint location")
    return resolved


def _split_family_count(split: str, family_index: int) -> int:
    if split == "train":
        base, remainder = divmod(TRAIN_ROW_COUNT, len(FAMILIES))
        return base + (1 if family_index < remainder else 0)
    if split in ROWS_PER_FAMILY:
        count = ROWS_PER_FAMILY[split]
        assert count is not None
        return count
    raise ValueError(f"Unknown split: {split!r}")


def _base(split: str, family: str, ordinal: int) -> int:
    return SEED + SPLIT_OFFSETS[split] + FAMILY_INDEX[family] * 37 + ordinal * 5


def _make_fixture(split: str, family: str, ordinal: int) -> dict[str, Any]:
    """Build one fully synthetic fixture without consulting external state."""
    n = _base(split, family, ordinal)

    if family == "tabular":
        return {
            "rows": [
                {"group": "north", "value": n + 2},
                {"group": "south", "value": n + 5},
                {"group": "north", "value": n + 8},
            ]
        }
    if family == "math_statistics":
        if ordinal % 2:
            samples = [n + 9, n + 1, n + 5, n + 3, n + 7]
        else:
            samples = [n + 7, n + 1, n + 5, n + 3]
        return {"samples": samples}
    if family == "sql_queryir":
        return {
            "rows": [
                {"segment": "a", "amount": n + 3, "active": True},
                {"segment": "b", "amount": n + 4, "active": False},
                {"segment": "c", "amount": n + 6, "active": True},
                {"segment": "d", "amount": n + 7, "active": True},
            ],
            "query_ir": {
                "filter": {"field": "active", "equals": True},
                "aggregate": {"function": "sum", "field": "amount"},
            },
        }
    if family == "cross_source_relations":
        return {
            "left": [
                {"key": "asset-a", "value": n + 20},
                {"key": "asset-b", "value": n + 31},
            ],
            "right": [
                {"key": "asset-a", "value": n + 18},
                {"key": "asset-b", "value": n + 35},
            ],
            "join": {
                "key": "key",
                "left_value": "value",
                "right_value": "value",
                "cardinality": "one_to_one",
            },
        }
    if family == "gis_crs":
        return {
            "crs": {
                "authority": "EPSG",
                "code": 32635,
                "datum": "WGS84",
                "projected": True,
                "units": "metre",
                "axis_order": ["easting", "northing"],
            },
            "polygon_extent": {
                "width_m": 100 * (n % 5 + 1),
                "height_m": 100 * (n % 3 + 2),
            },
        }
    if family == "gtfs_calendar":
        start = date(2032, 1, 5) + timedelta(days=n % 21)
        end = start + timedelta(days=13)
        service_days = [
            start + timedelta(days=offset)
            for offset in range(14)
            if (start + timedelta(days=offset)).weekday() in {0, 2, 4}
        ]
        added_day = next(
            start + timedelta(days=offset)
            for offset in range(14)
            if (start + timedelta(days=offset)).weekday() in {5, 6}
        )
        mode = ordinal % 3
        return {
            "calendar": {
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "weekdays": [0, 2, 4],
                "added_dates": [added_day.isoformat()] if mode == 0 else [],
                "removed_dates": [service_days[0].isoformat()] if mode == 1 else [],
            }
        }
    if family == "ifc_properties":
        area_a, area_b, wall_area = n + 10, n + 15, n + 90
        return {
            "step_lines": [
                "ISO-10303-21;",
                "HEADER;",
                "FILE_DESCRIPTION(('Synthetic IFC4 fixture'),'2;1');",
                "FILE_NAME('synthetic.ifc','2032-01-01T00:00:00',('Synthetic Generator'),('Synthetic'),'','','');",
                "FILE_SCHEMA(('IFC4'));",
                "ENDSEC;",
                "DATA;",
                "#1=IFCSPACE('0AAAAAAAAAAAAAAAAAAAAA',$,'Synthetic Space A',$,$,$,$,$,.ELEMENT.,.INTERNAL.,$);",
                f"#2=IFCQUANTITYAREA('FloorArea',$,$,{area_a}.0,$);",
                "#3=IFCELEMENTQUANTITY('1AAAAAAAAAAAAAAAAAAAAA',$,'Qto Space A',$,$,(#2));",
                "#4=IFCRELDEFINESBYPROPERTIES('2AAAAAAAAAAAAAAAAAAAAA',$,'Rel Space A',$,(#1),#3);",
                "#5=IFCSPACE('3AAAAAAAAAAAAAAAAAAAAA',$,'Synthetic Space B',$,$,$,$,$,.ELEMENT.,.INTERNAL.,$);",
                f"#6=IFCQUANTITYAREA('FloorArea',$,$,{area_b}.0,$);",
                "#7=IFCELEMENTQUANTITY('4AAAAAAAAAAAAAAAAAAAAA',$,'Qto Space B',$,$,(#6));",
                "#8=IFCRELDEFINESBYPROPERTIES('5AAAAAAAAAAAAAAAAAAAAA',$,'Rel Space B',$,(#5),#7);",
                "#9=IFCWALL('6AAAAAAAAAAAAAAAAAAAAA',$,'Synthetic Wall',$,$,$,$,$,.NOTDEFINED.);",
                f"#10=IFCQUANTITYAREA('FloorArea',$,$,{wall_area}.0,$);",
                "#11=IFCELEMENTQUANTITY('7AAAAAAAAAAAAAAAAAAAAA',$,'Qto Wall',$,$,(#10));",
                "#12=IFCRELDEFINESBYPROPERTIES('8AAAAAAAAAAAAAAAAAAAAA',$,'Rel Wall',$,(#9),#11);",
                "ENDSEC;",
                "END-ISO-10303-21;",
            ],
            "query": {"entity": "IFCSPACE", "quantity": "FloorArea", "unit": "m2"},
        }
    if family == "dates_units":
        cases = (
            (date(2032, 2, 28), 1),  # crosses leap day
            (date(2032, 2, 29), 0),  # zero-day interval
            (date(2031, 12, 31), 1),  # crosses year boundary
            (date(2032, 1, 1), 31),  # month boundary and longer interval
        )
        start, elapsed = cases[(ordinal - 1) % len(cases)]
        distance_remainder = ((ordinal - 1) % 4) * 250
        return {
            "period": {"start_date": start.isoformat(), "end_date": (start + timedelta(days=elapsed)).isoformat()},
            "distance": {"value": (n + 10) * 1000 + distance_remainder, "unit": "metre"},
        }
    if family == "contradictions":
        return {
            "claims": [
                {"source_id": "synthetic-source-a", "field": "annual_total", "value": n, "unit": "unit"},
                {
                    "source_id": "synthetic-source-b",
                    "field": "annual_total",
                    "value": n + (1 if ordinal % 2 else 0),
                    "unit": "unit",
                },
            ]
        }
    if family == "tool_selection":
        return {
            "request": {"required_capabilities": ["sql", "group_by"]},
            "tools": [
                {"name": "python", "capabilities": ["math", "statistics"]},
                {"name": "sql_engine", "capabilities": ["sql", "group_by", "filter"]},
                {"name": "spatial_engine", "capabilities": ["gis", "crs"]},
            ],
        }
    if family == "evidence_locators":
        return {
            "record": {
                "measurements": [
                    {"id": "synthetic-measure-1", "value": n + 2},
                    {"id": "synthetic-measure-2", "value": n + 4},
                ]
            },
            "locators": [
                "/record/measurements/0/value",
                "/record/measurements/1/value",
            ],
        }
    if family == "insufficient_information":
        return {
            "request": {
                "required": ["value", "unit", "period"],
                "available": {"value": n},
            }
        }
    if family == "invalid_plan_repair":
        return {
            "steps": [
                {"id": "publish", "depends_on": ["validate"]},
                {"id": "build", "depends_on": []},
                {"id": "validate", "depends_on": ["build"]},
            ]
        }
    raise ValueError(f"Unknown family: {family!r}")


def _resolve_pointer(document: Any, pointer: str) -> Any:
    """Resolve a JSON Pointer using RFC 6901 token escaping."""
    if pointer == "":
        return document
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON Pointer: {pointer!r}")
    value = document
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict):
            if token not in value:
                raise ValueError(f"Unresolvable evidence pointer: {pointer!r}")
            value = value[token]
        elif isinstance(value, list):
            if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
                raise ValueError(f"Invalid array index in JSON Pointer: {pointer!r}")
            index = int(token)
            if index >= len(value):
                raise ValueError(f"Unresolvable evidence pointer: {pointer!r}")
            value = value[index]
        else:
            raise ValueError(f"Unresolvable evidence pointer: {pointer!r}")
    return value


def resolve_evidence(fixture: dict[str, Any], pointer: str) -> Any:
    """Resolve a row evidence locator against its synthetic fixture."""
    return _resolve_pointer(fixture, pointer)


def _split_step_arguments(payload: str) -> list[str]:
    arguments: list[str] = []
    current: list[str] = []
    depth = 0
    in_string = False
    index = 0
    while index < len(payload):
        character = payload[index]
        if character == "'":
            if in_string and index + 1 < len(payload) and payload[index + 1] == "'":
                current.extend(("'", "'"))
                index += 2
                continue
            in_string = not in_string
            current.append(character)
        elif not in_string and character == "(":
            depth += 1
            current.append(character)
        elif not in_string and character == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Malformed nested arguments in IFC STEP entity")
            current.append(character)
        elif not in_string and character == "," and depth == 0:
            arguments.append("".join(current).strip())
            current = []
        else:
            current.append(character)
        index += 1
    if in_string or depth != 0:
        raise ValueError("Unbalanced string or parentheses in IFC STEP entity")
    if current or payload:
        arguments.append("".join(current).strip())
    return arguments


def _step_string(value: str) -> str:
    value = value.strip()
    if len(value) < 2 or value[0] != "'" or value[-1] != "'":
        raise ValueError(f"Expected quoted IFC STEP string, got {value!r}")
    return value[1:-1].replace("''", "'")


def _step_references(value: str) -> list[str]:
    return re.findall(r"#\d+", value)


def _parse_ifc_step(fixture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lines = fixture.get("step_lines")
    if not isinstance(lines, list) or any(not isinstance(line, str) for line in lines):
        raise ValueError("IFC fixture must contain STEP text as a list of lines")
    trimmed = [line.strip() for line in lines]
    if not trimmed or trimmed[0] != "ISO-10303-21;" or trimmed[-1] != "END-ISO-10303-21;":
        raise ValueError("IFC STEP envelope is incomplete")
    if "HEADER;" not in trimmed or "DATA;" not in trimmed:
        raise ValueError("IFC STEP requires HEADER and DATA sections")

    entities: dict[str, dict[str, Any]] = {}
    in_data = False
    ended_data = False
    record_pattern = re.compile(r"^(#\d+)\s*=\s*([A-Z][A-Z0-9_]*)\((.*)\);$")
    for line_number, line in enumerate(trimmed, start=1):
        if line == "DATA;":
            if in_data or ended_data:
                raise ValueError("IFC STEP has multiple DATA sections")
            in_data = True
            continue
        if in_data and line == "ENDSEC;":
            in_data = False
            ended_data = True
            continue
        if not in_data:
            continue
        match = record_pattern.fullmatch(line)
        if not match:
            raise ValueError(f"Malformed IFC STEP entity at line {line_number}")
        entity_id, entity_type, raw_arguments = match.groups()
        if entity_id in entities:
            raise ValueError(f"Duplicate IFC STEP entity id {entity_id}")
        entities[entity_id] = {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "arguments": _split_step_arguments(raw_arguments),
            "line": line_number,
        }
    if in_data or not ended_data or not entities:
        raise ValueError("IFC STEP DATA section is incomplete or empty")
    return entities


def _ifc_step_computation(fixture: dict[str, Any]) -> tuple[int | float, list[str], dict[str, dict[str, Any]]]:
    query = fixture.get("query")
    if not isinstance(query, dict):
        raise ValueError("IFC STEP fixture requires a query")
    entity_type = query.get("entity")
    quantity_name = query.get("quantity")
    if query.get("unit") != "m2" or not isinstance(entity_type, str) or not isinstance(quantity_name, str):
        raise ValueError("IFC query must declare an entity, quantity, and m2 unit")
    entities = _parse_ifc_step(fixture)
    target_entities = {key: item for key, item in entities.items() if item["entity_type"] == entity_type}
    property_sets = {key: item for key, item in entities.items() if item["entity_type"] == "IFCELEMENTQUANTITY"}
    quantities = {key: item for key, item in entities.items() if item["entity_type"] == "IFCQUANTITYAREA"}
    if not target_entities:
        raise ValueError(f"IFC STEP contains no {entity_type} entities")

    total = Decimal(0)
    used_entities: set[str] = set()
    seen_targets: set[str] = set()
    for relation_id, relation in entities.items():
        if relation["entity_type"] != "IFCRELDEFINESBYPROPERTIES":
            continue
        arguments = relation["arguments"]
        if len(arguments) < 6:
            raise ValueError(f"Malformed IFC relation {relation_id}")
        related_ids = [item for item in _step_references(arguments[4]) if item in target_entities]
        if not related_ids:
            continue
        property_ids = _step_references(arguments[5])
        if len(property_ids) != 1 or property_ids[0] not in property_sets:
            raise ValueError(f"IFC relation {relation_id} has no resolvable element quantity")
        property_id = property_ids[0]
        property_arguments = property_sets[property_id]["arguments"]
        if len(property_arguments) < 6:
            raise ValueError(f"Malformed IFC element quantity {property_id}")
        quantity_ids = _step_references(property_arguments[5])
        matches = [
            quantity_id
            for quantity_id in quantity_ids
            if quantity_id in quantities
            and len(quantities[quantity_id]["arguments"]) >= 4
            and _step_string(quantities[quantity_id]["arguments"][0]) == quantity_name
        ]
        if len(matches) != 1:
            raise ValueError(f"IFC element quantity {property_id} must link one {quantity_name} area")
        quantity_id = matches[0]
        try:
            value = Decimal(quantities[quantity_id]["arguments"][3])
        except InvalidOperation as exc:
            raise ValueError(f"IFC area quantity {quantity_id} is not numeric") from exc
        if not value.is_finite():
            raise ValueError(f"IFC area quantity {quantity_id} is not finite")
        for target_id in related_ids:
            if target_id in seen_targets:
                raise ValueError(f"IFC entity {target_id} is related to quantities more than once")
            seen_targets.add(target_id)
            total += value
        used_entities.update((relation_id, property_id, quantity_id, *related_ids))
    if seen_targets != set(target_entities):
        raise ValueError("Every requested IFC entity must have exactly one linked quantity")
    result: int | float = int(total) if total == total.to_integral_value() else float(total)
    ordered_ids = sorted(used_entities, key=lambda entity_id: entities[entity_id]["line"])
    return result, ordered_ids, entities


def _solve_topological_plan(steps: list[dict[str, Any]]) -> list[str]:
    if not isinstance(steps, list):
        raise ValueError("Plan steps must be a list")
    identifiers = [step.get("id") for step in steps]
    if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
        raise ValueError("Every plan step needs a non-empty string id")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Plan step ids must be unique")
    known = set(identifiers)
    original_order = {identifier: index for index, identifier in enumerate(identifiers)}
    dependencies: dict[str, set[str]] = {}
    for step in steps:
        requires = step.get("depends_on", [])
        if not isinstance(requires, list) or any(item not in known for item in requires):
            raise ValueError("Plan dependencies must refer to existing steps")
        dependencies[step["id"]] = set(requires)

    ordered: list[str] = []
    remaining = set(identifiers)
    while remaining:
        ready = sorted(
            (identifier for identifier in remaining if dependencies[identifier].issubset(ordered)),
            key=original_order.__getitem__,
        )
        if not ready:
            raise ValueError("Plan contains a dependency cycle")
        chosen = ready[0]
        ordered.append(chosen)
        remaining.remove(chosen)
    return ordered


def solve(family: str, fixture: dict[str, Any], operation: dict[str, Any]) -> Any:
    """Recompute a row's answer from its fixture and declared operation."""
    if family not in OPERATION_NAMES:
        raise ValueError(f"Unknown family: {family!r}")
    if not isinstance(operation, dict) or operation.get("name") != OPERATION_NAMES[family]:
        raise ValueError(f"Operation does not match family {family!r}")
    if operation.get("parameters") != {}:
        raise ValueError("Only the declared empty operation-parameter object is supported")
    if not isinstance(fixture, dict):
        raise ValueError("Fixture must be a JSON object")

    if family == "tabular":
        rows = fixture.get("rows")
        if not isinstance(rows, list) or any(not isinstance(row.get("value"), int) for row in rows):
            raise ValueError("Tabular fixture must contain integer values")
        totals: dict[str, int] = {}
        for row in rows:
            group = row.get("group")
            if not isinstance(group, str):
                raise ValueError("Each tabular row needs a group")
            totals[group] = totals.get(group, 0) + row["value"]
        return {key: totals[key] for key in sorted(totals)}

    if family == "math_statistics":
        samples = fixture.get("samples")
        if not isinstance(samples, list) or not samples or any(type(value) is not int for value in samples):
            raise ValueError("Statistics fixture must contain integer samples")
        ordered = sorted(samples)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    if family == "sql_queryir":
        rows, query = fixture.get("rows"), fixture.get("query_ir")
        if not isinstance(rows, list) or not isinstance(query, dict):
            raise ValueError("QueryIR fixture requires rows and a query_ir object")
        filter_spec, aggregate = query.get("filter"), query.get("aggregate")
        if not isinstance(filter_spec, dict) or not isinstance(aggregate, dict):
            raise ValueError("QueryIR filter and aggregate must be objects")
        if aggregate.get("function") != "sum":
            raise ValueError("Only QueryIR sum aggregation is supported")
        filter_field, filter_value = filter_spec.get("field"), filter_spec.get("equals")
        aggregate_field = aggregate.get("field")
        matching = [row for row in rows if row.get(filter_field) == filter_value]
        values = [row.get(aggregate_field) for row in matching]
        if any(type(value) is not int for value in values):
            raise ValueError("Matching QueryIR values must be integers")
        return sum(values)

    if family == "cross_source_relations":
        left, right, join = fixture.get("left"), fixture.get("right"), fixture.get("join")
        if not isinstance(left, list) or not isinstance(right, list) or not isinstance(join, dict):
            raise ValueError("Cross-source fixture requires left, right, and join inputs")
        key_field = join.get("key")
        left_field, right_field = join.get("left_value"), join.get("right_value")
        left_by_key = {row[key_field]: row for row in left}
        right_by_key = {row[key_field]: row for row in right}
        if len(left_by_key) != len(left) or len(right_by_key) != len(right):
            raise ValueError("Join keys must be unique within each source")
        if join.get("cardinality") != "one_to_one":
            raise ValueError("Cross-source join must declare one_to_one cardinality")
        shared = sorted(left_by_key.keys() & right_by_key.keys())
        return [
            {"key": key, "delta": right_by_key[key][right_field] - left_by_key[key][left_field]}
            for key in shared
        ]

    if family == "gis_crs":
        crs, extent = fixture.get("crs"), fixture.get("polygon_extent")
        if not isinstance(crs, dict) or not isinstance(extent, dict):
            raise ValueError("GIS fixture requires CRS metadata and a polygon extent")
        if not (crs.get("authority") == "EPSG" and crs.get("code") == 32635):
            raise ValueError("Area computation requires the declared EPSG:32635 fixture CRS")
        if crs.get("projected") is not True or crs.get("units") != "metre":
            raise ValueError("Area computation requires a projected CRS with metre units")
        if crs.get("datum") != "WGS84" or crs.get("axis_order") != ["easting", "northing"]:
            raise ValueError("Area computation requires the declared datum and easting/northing axis order")
        width, height = extent.get("width_m"), extent.get("height_m")
        if type(width) is not int or type(height) is not int or width < 0 or height < 0:
            raise ValueError("Projected extent dimensions must be non-negative integer metres")
        area_m2 = width * height
        if area_m2 % 10_000:
            return area_m2 / 10_000
        return area_m2 // 10_000

    if family == "gtfs_calendar":
        calendar = fixture.get("calendar")
        if not isinstance(calendar, dict):
            raise ValueError("GTFS fixture requires a calendar object")
        start = date.fromisoformat(calendar["start_date"])
        end = date.fromisoformat(calendar["end_date"])
        if end < start:
            raise ValueError("GTFS calendar end precedes start")
        weekdays = calendar.get("weekdays")
        added = {date.fromisoformat(value) for value in calendar.get("added_dates", [])}
        removed = {date.fromisoformat(value) for value in calendar.get("removed_dates", [])}
        if not isinstance(weekdays, list) or any(type(day) is not int or day < 0 or day > 6 for day in weekdays):
            raise ValueError("GTFS weekdays must be integers from 0 to 6")
        count = 0
        current = start
        while current <= end:
            if current in added:
                count += 1
            elif current not in removed and current.weekday() in weekdays:
                count += 1
            current += timedelta(days=1)
        return count

    if family == "ifc_properties":
        result, _, _ = _ifc_step_computation(fixture)
        return result

    if family == "dates_units":
        period, distance = fixture.get("period"), fixture.get("distance")
        if not isinstance(period, dict) or not isinstance(distance, dict):
            raise ValueError("Date and unit fixture requires period and distance")
        if distance.get("unit") != "metre":
            raise ValueError("Distance conversion requires metre units")
        start = date.fromisoformat(period["start_date"])
        end = date.fromisoformat(period["end_date"])
        if end < start:
            raise ValueError("Period end precedes start")
        distance_m = distance.get("value")
        if type(distance_m) is not int or distance_m < 0:
            raise ValueError("Distance must be a non-negative integer number of metres")
        kilometres = distance_m / 1000
        if kilometres.is_integer():
            kilometres = int(kilometres)
        return {"elapsed_days": (end - start).days, "distance_km": kilometres}

    if family == "contradictions":
        claims = fixture.get("claims")
        if not isinstance(claims, list) or not claims:
            raise ValueError("Contradiction fixture requires at least one claim")
        fields = {(claim.get("field"), claim.get("unit")) for claim in claims}
        if len(fields) != 1:
            raise ValueError("Claims must refer to the same field and unit")
        values = {json.dumps(claim.get("value"), sort_keys=True) for claim in claims}
        ordered = sorted(claims, key=lambda claim: claim["source_id"])
        return {
            "status": "conflict" if len(values) > 1 else "consistent",
            "source_ids": [claim["source_id"] for claim in ordered],
            "values": [claim["value"] for claim in ordered],
        }

    if family == "tool_selection":
        request, tools = fixture.get("request"), fixture.get("tools")
        if not isinstance(request, dict) or not isinstance(tools, list):
            raise ValueError("Tool-selection fixture requires a request and tools")
        required = set(request.get("required_capabilities", []))
        candidates = [
            tool["name"]
            for tool in tools
            if required.issubset(set(tool.get("capabilities", [])))
        ]
        return {"selected_tool": min(candidates) if candidates else None}

    if family == "evidence_locators":
        locators = fixture.get("locators")
        if not isinstance(locators, list) or not locators:
            raise ValueError("Evidence-locator fixture requires a non-empty locator list")
        return [
            {"pointer": pointer, "value": _resolve_pointer(fixture, pointer)}
            for pointer in locators
        ]

    if family == "insufficient_information":
        request = fixture.get("request")
        if not isinstance(request, dict) or not isinstance(request.get("available"), dict):
            raise ValueError("Information fixture requires required and available fields")
        required = request.get("required")
        if not isinstance(required, list) or any(not isinstance(field, str) for field in required):
            raise ValueError("Required fields must be a list of names")
        missing = sorted(set(required) - request["available"].keys())
        return {
            "status": "insufficient_information" if missing else "sufficient_information",
            "missing": missing,
            "answer": None if missing else dict(request["available"]),
        }

    if family == "invalid_plan_repair":
        return {"ordered_steps": _solve_topological_plan(fixture.get("steps"))}

    raise ValueError(f"No deterministic solver for family: {family!r}")


def _evidence_items(family: str, fixture: dict[str, Any]) -> list[dict[str, Any]]:
    if family == "ifc_properties":
        _, entity_ids, entities = _ifc_step_computation(fixture)
        return [
            {
                "fixture": "fixture",
                "pointer": f"/step_lines/{entities[entity_id]['line'] - 1}",
                "line": entities[entity_id]["line"],
                "entity_id": entity_id,
                "entity_type": entities[entity_id]["entity_type"],
            }
            for entity_id in entity_ids
        ]
    fixed = {
        "tabular": ["/rows"],
        "math_statistics": ["/samples"],
        "sql_queryir": ["/rows", "/query_ir"],
        "cross_source_relations": ["/left", "/right", "/join"],
        "gis_crs": ["/crs", "/polygon_extent"],
        "gtfs_calendar": ["/calendar"],
        "dates_units": ["/period", "/distance"],
        "contradictions": ["/claims"],
        "tool_selection": ["/request", "/tools"],
        "insufficient_information": ["/request/required", "/request/available"],
        "invalid_plan_repair": ["/steps"],
    }
    if family == "evidence_locators":
        pointers = list(fixture["locators"])
    else:
        try:
            pointers = fixed[family]
        except KeyError as exc:
            raise ValueError(f"No evidence-pointer rule for family: {family!r}") from exc
    return [{"fixture": "fixture", "pointer": pointer} for pointer in pointers]


def _evidence_pointers(family: str, fixture: dict[str, Any]) -> list[str]:
    return [item["pointer"] for item in _evidence_items(family, fixture)]


def _prompt_prefix(split: str, family: str) -> str:
    if split not in SPLIT_INSTRUCTIONS or family not in FAMILY_TASKS:
        raise ValueError("Prompt requires a known split and family")
    return (
        f"{SPLIT_INSTRUCTIONS[split]}\n\n"
        f"Family: {family}\n"
        f"Operation: {OPERATION_NAMES[family]}\n"
        f"Task: {FAMILY_TASKS[family]}"
    )


def canonicalize_prompt(prompt: str) -> str:
    """Normalize prompt wording while replacing fixture contents with one marker."""
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be text")
    prefix, marker, payload = prompt.partition(PROMPT_FIXTURE_MARKER)
    if not marker:
        raise ValueError("Prompt is missing its fixture JSON section")
    try:
        json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("Prompt fixture section is not valid JSON") from exc
    normalized_prefix = " ".join(prefix.casefold().split())
    return f"{normalized_prefix} <fixture-json>"


def template_id_for(split: str, family: str) -> str:
    """Return a family-scoped wording-template ID, excluding fixture values."""
    template_text = _prompt_prefix(split, family) + PROMPT_FIXTURE_MARKER + "{}"
    canonical = canonicalize_prompt(template_text)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{split}/{family}/{digest}"


def _make_row(split: str, family: str, ordinal: int) -> dict[str, Any]:
    if split not in SPLITS or family not in FAMILY_INDEX or ordinal < 1:
        raise ValueError("Invalid split, family, or row ordinal")
    fixture = _make_fixture(split, family, ordinal)
    operation = {"name": OPERATION_NAMES[family], "parameters": {}}
    evidence = _evidence_items(family, fixture)
    for item in evidence:
        resolve_evidence(fixture, item["pointer"])
    prompt = (
        _prompt_prefix(split, family)
        + PROMPT_FIXTURE_MARKER
        + json.dumps(fixture, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    solution = solve(family, fixture, operation)
    target = {"operation": operation, "result": solution, "evidence": evidence}
    if family == "sql_queryir":
        target["query_ir"] = fixture["query_ir"]
    assistant_content = json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "row_id": f"{split}-{family}-{ordinal:04d}",
        "split": split,
        "family": family,
        "ordinal": ordinal,
        "template_id": template_id_for(split, family),
        "provenance": {
            "kind": "synthetic",
            "generator": SCHEMA_VERSION,
            "seed": SEED,
            "source_refs": [],
        },
        "fixture": fixture,
        "operation": operation,
        "solution": solution,
        "evidence": evidence,
        "prompt": prompt,
        "user_input": prompt,
        "target": target,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def generate_dataset(split: str) -> dict[str, Any]:
    """Generate one deterministic split, including exact declared row counts."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split!r}")
    rows = [
        _make_row(split, family, ordinal)
        for family_index, family in enumerate(FAMILIES)
        for ordinal in range(1, _split_family_count(split, family_index) + 1)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "split": split,
        "row_count": len(rows),
        "families": list(FAMILIES),
        "rows": rows,
    }


def generate_corpus() -> dict[str, dict[str, Any]]:
    """Generate and validate train, validation, and evaluation datasets."""
    corpus = {split: generate_dataset(split) for split in SPLITS}
    validate_corpus(corpus)
    return corpus


def validate_row(row: dict[str, Any]) -> None:
    """Recompute the answer, validate SFT records, and reject any mutation."""
    if not isinstance(row, dict):
        raise ValueError("Row must be a JSON object")
    split, family, ordinal = row.get("split"), row.get("family"), row.get("ordinal")
    if split not in SPLITS or family not in FAMILY_INDEX or type(ordinal) is not int:
        raise ValueError("Row identity has an unknown split/family or non-integer ordinal")
    if ordinal < 1 or ordinal > _split_family_count(split, FAMILY_INDEX[family]):
        raise ValueError("Row ordinal is outside the declared split/family range")
    try:
        computed = solve(row["family"], row["fixture"], row["operation"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Row is missing solver inputs") from exc
    if computed != row.get("solution"):
        raise ValueError(f"Solution mismatch for row {row.get('row_id')!r}")

    evidence = row.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError(f"Row {row.get('row_id')!r} has no evidence")
    for item in evidence:
        if not isinstance(item, dict) or item.get("fixture") != "fixture":
            raise ValueError(f"Malformed evidence in row {row.get('row_id')!r}")
        pointer = item.get("pointer")
        resolved = resolve_evidence(row["fixture"], pointer)
        if row["family"] == "ifc_properties":
            line = item.get("line")
            entity_id = item.get("entity_id")
            entity_type = item.get("entity_type")
            if (
                type(line) is not int
                or line < 1
                or line > len(row["fixture"].get("step_lines", []))
                or pointer != f"/step_lines/{line - 1}"
                or not isinstance(resolved, str)
                or f"{entity_id}={entity_type}(" not in resolved
            ):
                raise ValueError(f"IFC evidence does not identify its STEP line/entity in row {row.get('row_id')!r}")
    if evidence != _evidence_items(row["family"], row["fixture"]):
        raise ValueError(f"Evidence does not match operation inputs in row {row.get('row_id')!r}")

    prompt = row.get("prompt")
    if not isinstance(prompt, str) or row.get("user_input") != prompt:
        raise ValueError(f"Row {row.get('row_id')!r} is missing its user prompt")
    canonicalize_prompt(prompt)
    expected_template_id = template_id_for(row["split"], row["family"])
    if row.get("template_id") != expected_template_id:
        raise ValueError(f"Template ID is not linked to the prompt in row {row.get('row_id')!r}")
    target = row.get("target")
    expected_target = {"operation": row["operation"], "result": row["solution"], "evidence": evidence}
    if row["family"] == "sql_queryir":
        expected_target["query_ir"] = row["fixture"]["query_ir"]
    if target != expected_target:
        raise ValueError(f"Assistant target mismatch for row {row.get('row_id')!r}")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2 or messages[0] != {"role": "user", "content": prompt}:
        raise ValueError(f"SFT messages are malformed for row {row.get('row_id')!r}")
    if not isinstance(messages[1], dict) or messages[1].get("role") != "assistant":
        raise ValueError(f"SFT assistant message is malformed for row {row.get('row_id')!r}")
    assistant_content = messages[1].get("content")
    try:
        parsed_assistant = json.loads(assistant_content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"SFT assistant target is not JSON for row {row.get('row_id')!r}") from exc
    if parsed_assistant != target:
        raise ValueError(f"SFT assistant message does not match target for row {row.get('row_id')!r}")
    expected_assistant = json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if assistant_content != expected_assistant:
        raise ValueError(f"Assistant target is not canonical JSON for row {row.get('row_id')!r}")

    try:
        canonical = _make_row(row["split"], row["family"], row["ordinal"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Row identity is invalid") from exc
    if canonical != row:
        raise ValueError(f"Canonical row integrity mismatch for {row.get('row_id')!r}")


def _expected_dataset_count(split: str) -> int:
    if split == "train":
        return TRAIN_ROW_COUNT
    if split == "validation":
        return VALIDATION_ROW_COUNT
    if split == "evaluation":
        return EVALUATION_ROW_COUNT
    raise ValueError(f"Unknown split: {split!r}")


def validate_dataset(dataset: dict[str, Any], expected_split: str | None = None) -> None:
    """Validate row counts, exact family coverage, and per-row integrity."""
    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object")
    required_keys = {"schema_version", "seed", "split", "row_count", "families", "rows"}
    if set(dataset) != required_keys:
        raise ValueError("Dataset has unexpected or missing fields")
    split = dataset.get("split")
    if split not in SPLITS or (expected_split is not None and split != expected_split):
        raise ValueError(f"Unexpected dataset split: {split!r}")
    expected_count = _expected_dataset_count(split)
    rows = dataset.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f"{split} must contain exactly {expected_count} rows")
    expected_metadata = {
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "split": split,
        "row_count": expected_count,
        "families": list(FAMILIES),
    }
    if any(dataset.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError(f"Invalid metadata for {split} dataset")

    seen_ids: set[str] = set()
    family_counts = {family: 0 for family in FAMILIES}
    template_families: dict[str, str] = {}
    for row in rows:
        validate_row(row)
        if row["split"] != split:
            raise ValueError("Row split does not match its dataset")
        if row["row_id"] in seen_ids:
            raise ValueError(f"Duplicate row ID: {row['row_id']!r}")
        seen_ids.add(row["row_id"])
        family_counts[row["family"]] += 1
        previous_family = template_families.setdefault(row["template_id"], row["family"])
        if previous_family != row["family"]:
            raise ValueError("A template ID is assigned to multiple families")
    if set(family_counts) != set(FAMILIES) or any(count == 0 for count in family_counts.values()):
        raise ValueError(f"{split} dataset does not cover all 13 families")
    expected_ids = [
        f"{split}-{family}-{ordinal:04d}"
        for family_index, family in enumerate(FAMILIES)
        for ordinal in range(1, _split_family_count(split, family_index) + 1)
    ]
    if [row["row_id"] for row in rows] != expected_ids:
        raise ValueError(f"{split} rows do not match the canonical family counts and ordering")


def validate_corpus(corpus: dict[str, dict[str, Any]]) -> None:
    """Validate all splits and enforce disjoint canonical prompt wording."""
    if not isinstance(corpus, dict) or set(corpus) != set(SPLITS):
        raise ValueError(f"Corpus must contain exactly these splits: {', '.join(SPLITS)}")
    template_sets: dict[str, set[str]] = {}
    canonical_prompts: dict[str, set[str]] = {}
    for split in SPLITS:
        dataset = corpus[split]
        validate_dataset(dataset, expected_split=split)
        template_sets[split] = {row["template_id"] for row in dataset["rows"]}
        canonical_prompts[split] = {canonicalize_prompt(row["prompt"]) for row in dataset["rows"]}
    for index, split in enumerate(SPLITS):
        for other_split in SPLITS[index + 1 :]:
            overlap = template_sets[split] & template_sets[other_split]
            if overlap:
                raise ValueError(f"Template IDs overlap between {split} and {other_split}")
            prompt_overlap = canonical_prompts[split] & canonical_prompts[other_split]
            if prompt_overlap:
                raise ValueError(f"Canonical prompt text overlaps between {split} and {other_split}")


def _manifest(corpus: dict[str, dict[str, Any]]) -> dict[str, Any]:
    file_hashes = {
        f"{split}.json": hashlib.sha256(_json_bytes(corpus[split])).hexdigest()
        for split in SPLITS
    }
    file_hashes["curriculum.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "family_count": len(FAMILIES),
        "families": list(FAMILIES),
        "canonical_prompt_wording_disjoint": True,
        "template_definition": "family-scoped normalized prompt wording with fixture JSON removed; family and operation recur across splits",
        "family_coverage": "all 13 families occur in each split; no family-held-out evaluation is claimed",
        "sha256": file_hashes,
        "splits": {
            split: {
                "rows": corpus[split]["row_count"],
                "template_count": len({row["template_id"] for row in corpus[split]["rows"]}),
            }
            for split in SPLITS
        },
    }


def _json_bytes(value: Any) -> bytes:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return text.encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_json_bytes(value))


def write_corpus(output_dir: str | Path, corpus: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Write a new immutable synthetic corpus, or accept an identical rerun."""
    data = corpus if corpus is not None else generate_corpus()
    validate_corpus(data)
    destination = _guard_synthetic_path(output_dir, "Synthetic corpus output")
    manifest = _manifest(data)
    payloads = {
        **{f"{split}.json": _json_bytes(data[split]) for split in SPLITS},
        "manifest.json": _json_bytes(manifest),
    }
    destination_is_empty = False
    if destination.exists():
        if not destination.is_dir():
            raise ValueError("Synthetic corpus destination exists and is not a directory")
        children = list(destination.iterdir())
        if not children:
            destination_is_empty = True
        elif {child.name for child in children} == set(payloads) and not any(child.is_symlink() for child in children):
            try:
                if load_corpus(destination) == data:
                    return json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
                pass
            raise FileExistsError("Refusing to overwrite or replace a different corpus snapshot")
        else:
            raise FileExistsError("Refusing to overwrite or replace a non-canonical corpus snapshot")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        for name, payload in payloads.items():
            (temporary / name).write_bytes(payload)
        if destination_is_empty:
            created: list[Path] = []
            try:
                for staged in temporary.iterdir():
                    target = destination / staged.name
                    staged.replace(target)
                    created.append(target)
                temporary.rmdir()
            except Exception:
                for target in created:
                    target.unlink(missing_ok=True)
                raise
        else:
            temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def load_corpus(input_dir: str | Path) -> dict[str, dict[str, Any]]:
    source = _guard_synthetic_path(input_dir, "Synthetic corpus input")
    if not source.is_dir():
        raise ValueError("Synthetic corpus input must be a local directory")

    def read_member(name: str, maximum_bytes: int) -> bytes:
        member = source / name
        if member.is_symlink():
            raise ValueError(f"Refusing symlink in synthetic corpus: {name}")
        resolved = member.resolve(strict=True)
        try:
            resolved.relative_to(source)
        except ValueError as exc:
            raise ValueError(f"Synthetic corpus member escapes its directory: {name}") from exc
        if any(_protected_path_component(part) for part in resolved.parts):
            raise ValueError(f"Synthetic corpus member resolves into a protected path: {name}")
        if not resolved.is_file() or resolved.stat().st_size > maximum_bytes:
            raise ValueError(f"Synthetic corpus member is missing or too large: {name}")
        return resolved.read_bytes()

    raw_splits = {split: read_member(f"{split}.json", 32 * 1024 * 1024) for split in SPLITS}
    raw_manifest = read_member("manifest.json", 1024 * 1024)
    corpus = {split: json.loads(raw_splits[split].decode("utf-8")) for split in SPLITS}
    validate_corpus(corpus)
    manifest = json.loads(raw_manifest.decode("utf-8"))
    expected_manifest = _manifest(corpus)
    for name in SPLITS:
        if manifest.get("sha256", {}).get(f"{name}.json") != hashlib.sha256(raw_splits[name]).hexdigest():
            raise ValueError(f"SHA-256 mismatch for synthetic split {name}")
    recorded_generator_hash = manifest.get("sha256", {}).get("curriculum.py")
    if not isinstance(recorded_generator_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded_generator_hash):
        raise ValueError("Synthetic corpus manifest has no valid generator-source SHA-256")
    expected_manifest["sha256"]["curriculum.py"] = recorded_generator_hash
    if manifest != expected_manifest:
        raise ValueError("Synthetic corpus manifest does not match its rows or split hashes")
    return corpus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or validate the synthetic APEX science curriculum.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate", help="write train, validation, evaluation, and manifest JSON")
    generate_parser.add_argument("--output-dir", required=True, help="destination directory for generated JSON files")
    validate_parser = subparsers.add_parser("validate", help="validate curriculum JSON files in a directory")
    validate_parser.add_argument("--input-dir", required=True, help="directory containing the three split JSON files")
    args = parser.parse_args(argv)

    if args.command == "generate":
        manifest = write_corpus(args.output_dir)
    else:
        manifest = _manifest(load_corpus(args.input_dir))
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
