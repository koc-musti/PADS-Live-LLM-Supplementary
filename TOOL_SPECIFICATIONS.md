# Tool Specifications and Execution Constraints

## 1. Available Evidence Tools

| Tool | Arguments | Evidence scope |
|---|---|---|
| get_classification | None | Recorded PADS |
| get_anomalies | limit, offset | Recorded and synthetic |
| get_signal_quality | limit, offset | Recorded and synthetic |
| get_personal_baseline | None | Synthetic |
| get_longitudinal_trend | limit, offset, session_index | Synthetic |
| get_session_history | limit, offset | Recorded and synthetic |

All tools are read-only.

## 2. Argument Constraints

- Page size (`limit`): integer from 1 to 30; default 20.
- Offset: nonnegative integer; agent limit 100,000.
- Session index: integer from 1 to 100,000.
- Exact session retrieval requires offset zero.
- Unknown tools and unexpected arguments are rejected.
- Repeated tool calls are rejected.
- Invalid model-generated page sizes may be repaired
  without changing the evidence scope.

Subject identity and data origin are established
by the application, not by model-generated arguments.

## 3. Execution Budgets

| Parameter | Value |
|---|---:|
| Maximum retrieval model rounds | 5 |
| Maximum retrieval tool calls | 8 |
| Maximum retrieved evidence characters | 45000 |
| Model context window | 16384 tokens |
| Retrieval output budget | 1200 tokens |
| Selector output budget | 256-768 tokens |
| Maximum admissible catalog entries | 80 |
| Maximum selected fact identifiers | 8 |
| Selector input character budget | 40000 |
| Temperature | 0.0 |
| Seed | 42 |

The fifth retrieval round cannot execute additional
tool calls. Retrieval failure, incomplete model
responses and exhausted budgets can terminate the
process without producing a verified response.

## 4. Evidence Scope and Provenance

The SQLite connection is opened in read-only mode
with query-only operation enabled.

Evidence is associated with a subject, data origin
and assessment or experiment reference.

Returned evidence scope is checked against
the application-defined scope.

Retrieval status distinguishes successful retrieval,
unavailable data, non-applicability and partial data.

## 5. Fact Selection and Verification

The model selects fact IDs using a JSON schema
whose allowed identifiers are derived from the
admissible fact catalog.

Example selector output:

```json
{
  "fact_ids": ["latest_monitoring", "latest_eligible"],
  "combine_counts": false
}
```

This example illustrates the response structure;
actual identifiers depend on the retrieved catalog.

The backend validates identifier membership,
uniqueness, structure and selection size.
Compatible anomaly counts may be combined
deterministically using verified event populations.

Controlled rendering adds research-context
and non-diagnostic statements.

Invalid selections may result in a restricted
availability fallback or rejection.

## 6. Prompt-Level vs Programmatic Controls

Prompt-level instructions guide evidence relevance,
tool selection, pagination and interpretation.

Programmatic controls enforce the available
tool interface, argument constraints, evidence
scope, execution budgets and fact-ID validation.

These controls do not establish complete semantic
correctness or clinical validity.

## 7. Implementation References

- `src/llm/agent.py`: retrieval loop and tool schemas.
- `src/llm/evidence.py`: evidence access and scope.
- `src/llm/verified_agent.py`: selection and rendering.
- `src/llm/query_refinement.py`: atomic fact construction
  and bounded deterministic refinement.
