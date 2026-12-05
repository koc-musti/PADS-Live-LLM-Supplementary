# PADS-Live: LLM Supplementary Material

Supplementary implementation material for:

**PADS-Live: Quality-Aware and LLM-Assisted
Personalized Parkinson's Disease Monitoring**

## Overview

PADS-Live combines deterministic signal analysis,
machine learning, personalized monitoring and
constrained local LLM interaction.

This repository documents the LLM component of
the research prototype.

## Repository Contents

- [PROMPTS.md](PROMPTS.md): Original retrieval,
  refined retrieval and fact-selection prompts.
- [TOOL_SPECIFICATIONS.md](TOOL_SPECIFICATIONS.md):
  Available tools, arguments and execution constraints.
- [agent.py](src/llm/agent.py): Iterative evidence retrieval.
- [verified_agent.py](src/llm/verified_agent.py):
  Fact selection, validation and controlled rendering.
- [evidence.py](src/llm/evidence.py):
  Scoped read-only evidence access.
- [query_refinement.py](src/llm/query_refinement.py):
  Atomic facts and deterministic query refinement.

## Agent Decision Mechanism

The language model selects relevant evidence tools
and their arguments based on the user query.
The backend validates and executes these calls.

Returned structured evidence is appended to the
model's message history, enabling subsequent tool
decisions to depend on previous results.

After successful retrieval, the backend constructs
an admissible fact catalog. The same language model
selects relevant fact identifiers using a separate prompt
and a constrained JSON schema.

The selected identifiers are validated programmatically.
The final response is assembled from trusted catalog
entries rather than unrestricted model-generated prose.

## Conceptual Workflow

```mermaid
flowchart TD
    A[User query] --> B[Fixed application scope]
    B --> C[LLM tool selection]
    C --> D[Deterministic call validation]
    D --> E[Read-only evidence retrieval]
    E --> F[Append tool result to context]
    F --> G{Additional tool calls?}
    G -->|Yes, within budget| C
    G -->|No| H[Admissible fact catalog]
    H --> I[LLM fact selection]
    I --> J[Deterministic verification]
    J -->|Valid| K[Controlled response]
    J -->|Invalid| L[Restricted fallback or rejection]
    D -->|Invalid or budget exceeded| L
```

The diagram summarizes the general retrieval path.
Certain bounded longitudinal queries also have
deterministic refinement implementations.

## Model Configuration

The local model is configurable. The source snapshot
retains Qwen3.5 9B as its default argument.
Gemma 4 12B was selected in the reported
model-comparison experiments.

## Scope and Limitations

This repository contains selected implementation
modules, not the complete PADS-Live application.
The modules depend on other project components,
including storage modules and analytical databases.

No patient database, model weights or private
evaluation fixtures are distributed here.

Fact-ID verification does not guarantee semantic
completeness, relevance or clinical correctness.

The system is a research prototype and is not
intended to provide clinical diagnoses.

## Source Provenance

Original application commit:

`cb6cad3ca6b54c961d170836780910dc5e240ed1`

The included Python files are preserved from this
source revision without implementation changes.
