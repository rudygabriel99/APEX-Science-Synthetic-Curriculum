# Dataset card — APEX-Science Synthetic Curriculum v4

## Identity and provenance

- Developer: NEXIOM (Bolivia).
- Version: `v4`; schema `apex-science-curriculum/v4`.
- Seed: `73129`.
- Proposed licence: Apache-2.0.
- Format: JSON (metadata and `rows` array), with supervised chat messages in each row.
- Languages: English prompts and structured JSON targets.
- Intended model: Qwen3.5-2B, proposed LoRA/QLoRA, subject to competition approval.

The generator builds fixtures from fixed formulas, constants and split/family/ordinal values. Targets are computed by deterministic Python routines, and evidence references resolve to JSON pointers within the synthetic fixture. The code does not load external source materials or invoke a generative model. Every one of the 1,260 rows declares `provenance.kind = synthetic` and an empty `source_refs` list. The reviewed snapshot was regenerated exactly from the supplied generator without any competitive datasets. This confirms the construction of this release; it does not audit all historical project activity or establish the originality of every design decision independently of the team's representations.

## Families

| Family | Task |
|---|---|
| `tabular` | Grouped sums |
| `math_statistics` | Median for odd and even samples |
| `sql_queryir` | Bounded filter and sum aggregation with structured QueryIR |
| `cross_source_relations` | One-to-one synthetic join and deltas |
| `gis_crs` | Projected rectangular area in hectares |
| `gtfs_calendar` | Inclusive service-day counting with exceptions |
| `ifc_properties` | Parse synthetic IFC STEP and sum space quantities |
| `dates_units` | Date differences and metre-to-kilometre conversion |
| `contradictions` | Compare conflicting claims and preserve provenance |
| `tool_selection` | Select a tool that meets capability constraints |
| `evidence_locators` | Resolve JSON Pointers |
| `insufficient_information` | Identify missing fields and abstain |
| `invalid_plan_repair` | Stable topological ordering of dependent steps |

## Data fields

Each row includes `row_id`, `split`, `family`, `ordinal`, `template_id`, `provenance`, `fixture`, `operation`, `solution`, `evidence`, `prompt`, `user_input`, `target` and `messages`. The input contains the fixture and an explicit task/operation description. The assistant message contains the structured computed target and supporting pointers. SQL/QueryIR rows also include the structured query.

## Split design and limitations

Training has 1,000 rows; validation and evaluation each have 130 rows. All 13 families occur in all splits. Normalized full prompt wording (with fixture JSON removed) is disjoint between splits, but the same family-level task and operation recur. There are only 13 wording templates per split, 39 total. The split distinction partly relies on split-specific instructions, not independently authored task families.

An exact canonical-JSON comparison of fixture objects found 719 distinct fixtures in training, 105 in validation and 105 in evaluation. Each pair of splits shares five distinct fixture objects: three GIS fixtures, one tool-selection fixture and one plan-repair fixture. Thus there are exact duplicates both within and across splits. The rows have distinct IDs, but they are not 1,260 independent scenarios. These limitations are disclosed rather than removing rows or changing the original V4 snapshot.

The curriculum is small, highly structured and often explicitly specifies the operation. It does not establish robust operation selection from unrestricted natural language, broad real-world document retrieval, multi-domain generalization or performance on competition Test. The validator recomputes solutions using the generator's own solver; the included tests provide additional checks but do not constitute an independent audit of every answer. No claim of model improvement is made. Validation/evaluation should not be used for gradient updates; a separate independently designed development benchmark is needed to measure generalization. Any expanded curriculum should be separately versioned and its eligibility clarified before use.

## Competition separation

No competition questions, source files, indices, generated competitive answers, model weights or inference ledgers are included in this release. This review verified the included files and the generator's self-contained execution, not the complete history of the team. The dataset is submitted for review, not represented as already approved.
