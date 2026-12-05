# Clarify-then-extract

A small LangGraph + Ollama research prototype for scientific-paper extraction.
The agent receives a request such as:

> Extract polymer type and particle size from these microplastics papers.

Before extraction, it identifies underspecified constraints—such as experiment
scope or particle-size units—asks up to three questions, and sends those
questions to a simulated user with hidden requirements. It then extracts
structured rows from the paper text.

The project tests whether clarification improves extraction accuracy compared
with extracting directly from the original request.

## Workflow

```text
request + papers
      │
      ▼
inspect request for missing constraints
      │
      ├── no clarification ───────────────┐
      │                                   │
      ▼                                   │
ask 1–3 questions                        │
      │                                   │
      ▼                                   │
simulated user answers hidden requirements
      │                                   │
      └───────────────┬───────────────────┘
                      ▼
             structured extraction
```

The graph is implemented with LangGraph nodes for inspection, simulated-user
response, and extraction. Ollama is accessed through its local `/api/chat`
endpoint with JSON output enabled.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com/) for model-backed runs
- A local Ollama model, for example `llama3.1:8b`

The runtime dependencies are listed in both `pyproject.toml` and
`requirements.txt`. Test dependencies are in the optional `dev` extra and
`requirements-dev.txt`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Start Ollama and download a model when using the Ollama backend:

```bash
ollama serve
ollama pull llama3.1:8b
```

The defaults are:

```text
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
```

Override them with environment variables or the CLI `--model` option.

## Usage

Run one deterministic fixture task without Ollama:

```bash
python -m clarify_extract.cli run --task T01 --backend offline
```

Run one task through LangGraph and Ollama:

```bash
python -m clarify_extract.cli run \
  --task T01 \
  --backend ollama \
  --model llama3.1:8b
```

Run the reproducible 20-task comparison:

```bash
python -m clarify_extract.cli evaluate --backend offline
```

Run the same evaluation with Ollama:

```bash
python -m clarify_extract.cli evaluate \
  --backend ollama \
  --model llama3.1:8b \
  --output results/ollama-evaluation.json
```

Each evaluation writes a JSON report containing per-task predictions, expected
rows, questions, and aggregate exact-match accuracy.

## Evaluation design

The fixture contains ten compact synthetic microplastics-paper records. Each
record reports:

- a polymer type;
- a digestion/recovery particle-size measurement in µm; and
- an accelerated-aging particle-size measurement in nm.

There are 20 tasks: ten target digestion/recovery and ten target accelerated
aging. The requests intentionally leave at least one constraint underspecified.

Two conditions are compared:

1. **No clarification:** the extractor sees only the original request and paper
   text.
2. **Clarification:** the agent asks up to three questions, the simulated user
   answers from hidden task requirements, and the extractor sees the resulting
   transcript.

The primary metric is exact task accuracy: every paper row must have the right
paper ID, polymer type, numeric size, unit, and experiment.

## Results

The checked deterministic fixture evaluation is:

| condition | correct tasks | exact accuracy |
| --- | ---: | ---: |
| no clarification | 10 / 20 | 50% |
| clarification | 20 / 20 | 100% |

This result validates the fixture and evaluation plumbing; it is not evidence
of general scientific-paper performance. The offline extractor uses structured
fixture metadata intentionally. The Ollama result should be reported separately
for the exact model, prompts, and runtime used.

## Testing

Run the unit tests and deterministic evaluation:

```bash
pytest
python -m clarify_extract.cli evaluate --backend offline
```

The test suite verifies the real LangGraph graph, the clarification path, the
20-task fixture, and the Ollama client boundary using a fake client. It does
not require an Ollama server.

GitHub Actions runs the same checks on Python 3.11 and 3.12.

## Repository layout

```text
src/clarify_extract/
  cli.py             command-line interface and evaluation scoring
  dataset.py         synthetic papers, hidden requirements, and tasks
  graph.py           LangGraph workflow and offline backend
  models.py          shared dataclasses
  ollama_client.py   local Ollama HTTP/JSON client
tests/
  test_offline.py    unit and integration-boundary tests
results/
  evaluation.json    checked offline evaluation report
```

## Limitations and next steps

- The paper texts are synthetic fixtures, not real PDFs or a literature corpus.
- Twenty tasks are a smoke-test benchmark, not a statistically strong study.
- The simulated user is an oracle over hidden requirements; real users can
  misunderstand or omit answers.
- Exact-match scoring does not provide partial credit or confidence calibration.
- PDF parsing, citation-span grounding, duplicate resolution, and retrieval are
  not implemented yet.
- Ollama latency and output quality depend on the selected local model.

The next research milestone is to replace the fixture texts with a small,
licensed set of real microplastics papers and add citation-grounded extraction.

