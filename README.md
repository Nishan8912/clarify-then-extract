# clarify-then-extract

LangGraph and Ollama implementation for extracting structured information from
scientific papers after resolving underspecified user requests.

## Overview

The experiment evaluates whether clarifying questions improve extraction of
microplastics measurements. Requests may omit the experiment, output units,
polymer or site filters, and the policy for missing measurements. A question
generator receives the request and paper titles, a simulated user answers using
hidden task requirements, and an extractor receives the papers and the resulting
conversation.

The study is motivated by Huang et al. (2025), who examine proactive
information gathering by language models:

> Huang, Tenghao, et al. “Teaching Language Models To Gather Information
> Proactively.” *Findings of EMNLP 2025*, pp. 15588–15599.
> [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.843/)

## Installation

Requirements:

- Python 3.11 or later
- [Ollama](https://ollama.com/), for model-backed runs
- `llama3.1:8b` and/or `qwen2.5:7b`, for the reported evaluations

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Start Ollama and install the models as needed:

```bash
ollama serve
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

The default Ollama endpoint is `http://localhost:11434`. Set `OLLAMA_HOST` or
`OLLAMA_MODEL` to override the defaults.

## Usage

Run one task with the deterministic test backend:

```bash
python -m clarify_extract.cli run \
  --task T01 \
  --backend offline \
  --condition proactive
```

Run one task with Ollama:

```bash
python -m clarify_extract.cli run \
  --task T01 \
  --backend ollama \
  --model llama3.1:8b \
  --condition proactive \
  --seed 0
```

Run the complete evaluation for either model:

```bash
python -m clarify_extract.cli evaluate \
  --backend ollama \
  --model llama3.1:8b \
  --condition all \
  --seeds 3 \
  --output results/llama3.1-8b.json
```

Summarize one or more result files:

```bash
python -m clarify_extract.cli summarize \
  results/llama3.1-8b.json \
  results/qwen2.5-7b.json
```

Temperature is set to zero. The seed is passed to Ollama and aggregate values
are reported as mean ± sample standard deviation across seeds.

## Experimental conditions

| Condition | Description |
| --- | --- |
| `none` | Extract without asking questions. |
| `rule` | Ask questions using deterministic rules. |
| `plain` | Ask an Ollama model to ask up to three questions when the request is unclear. |
| `proactive` | Ask an Ollama model to identify missing experiment, unit, filter, paper/site, and missing-value requirements. |

The question stage receives only the request and paper titles. The simulated
user receives the hidden requirements and the questions, and answers only what
was asked. The extraction stage receives the request, paper text, and question
transcript.

## Dataset

The dataset is stored in `data/papers.json` and `data/tasks.json`.

- 12 handwritten synthetic paper records;
- 3–5 papers per task, with a different subset for each task;
- polymer types and sampling sites;
- digestion/recovery and accelerated-aging measurements;
- measurements in nm, µm, and mm;
- distractor values such as filter sizes, sample masses, and temperatures;
- table-like text in multiple records;
- missing measurements in multiple records;
- 20 tasks, including four fully specified tasks with `gap: false`.

Gold rows are computed from the structured measurements, task filters, unit
conversion, and missing-value policy. The extractor uses the paper text rather
than the structured gold fields.

## Metrics

The evaluator reports:

- exact task accuracy;
- row-level precision, recall, and F1;
- mean questions per task;
- unnecessary-question rate on `gap: false` tasks;
- requirement coverage for experiment, output unit, polymer filter, sampling
  site, and missing-value policy.

A row is correct when its paper ID, polymer type, and unit match the gold row
and its numeric value is within 1% relative error. Null values are scored using
the task's missing-value policy.

## Results

Results below are from 20 tasks, four conditions, and three seeds per model.
All reported seed standard deviations were 0.000.

| Model | Condition | Exact accuracy | Row F1 | Mean questions | Unnecessary-question rate | Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama3.1:8b | none | 0.050 ± 0.000 | 0.065 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| llama3.1:8b | rule | 0.050 ± 0.000 | 0.062 ± 0.000 | 1.800 ± 0.000 | 0.500 ± 0.000 | 0.360 ± 0.000 |
| llama3.1:8b | plain | 0.050 ± 0.000 | 0.048 ± 0.000 | 2.550 ± 0.000 | 1.000 ± 0.000 | 0.460 ± 0.000 |
| llama3.1:8b | proactive | 0.050 ± 0.000 | 0.071 ± 0.000 | 3.000 ± 0.000 | 1.000 ± 0.000 | 0.640 ± 0.000 |
| qwen2.5:7b | none | 0.100 ± 0.000 | 0.110 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| qwen2.5:7b | rule | 0.150 ± 0.000 | 0.150 ± 0.000 | 1.800 ± 0.000 | 0.500 ± 0.000 | 0.360 ± 0.000 |
| qwen2.5:7b | plain | 0.100 ± 0.000 | 0.125 ± 0.000 | 2.800 ± 0.000 | 1.000 ± 0.000 | 0.500 ± 0.000 |
| qwen2.5:7b | proactive | 0.100 ± 0.000 | 0.146 ± 0.000 | 1.300 ± 0.000 | 1.000 ± 0.000 | 0.520 ± 0.000 |

On this dataset, clarification did not improve exact accuracy for
`llama3.1:8b`. For `qwen2.5:7b`, the rule condition had the highest exact
accuracy. Proactive questioning produced higher row F1 and coverage than plain
questioning for both models, but the exact-task results are not sufficient to
support deployment or inclusion in an SOP.

Examples from seed 0:

- `llama3.1:8b`, task `T01`: plain asked “What is the unit of measurement for
  particle size?” Proactive asked “What units would you like the particle size
  to be in (e.g. micrometers, nanometers)?”
- `llama3.1:8b`, task `T02`: plain asked “What units are the particle sizes
  measured in?” Proactive asked “Which papers count for PP particles?”
- `qwen2.5:7b`, task `T10`: plain asked “Which specific sections or tables in
  the papers should we focus on for the accelerated aging data?” Proactive asked
  “Which specific accelerated aging conditions should be used for the polymers
  P04, P08, and P11?”

## Testing

The test suite does not require Ollama:

```bash
pytest
python -m clarify_extract.cli evaluate \
  --backend offline \
  --condition all \
  --seeds 3 \
  --output /tmp/offline-all.json
python -m clarify_extract.cli summarize /tmp/offline-all.json
```

Tests cover data validation, gold-row computation, unit conversion, relative
tolerance, null handling, requirement coverage, and graph routing using a fake
Ollama client. GitHub Actions runs the tests on Python 3.11 and 3.12.

## Repository structure

```text
data/                    handwritten papers and tasks
src/clarify_extract/
  cli.py                 evaluation and summary commands
  dataset.py             data loading, validation, and gold rows
  graph.py               LangGraph workflow and Ollama prompts
  metrics.py             scoring and coverage metrics
  models.py              dataclasses for papers, tasks, and results
  ollama_client.py       local Ollama HTTP client
tests/                   tests that do not require Ollama
results/                 per-task model evaluation reports
```

## Limitations

- The papers are synthetic and do not replace a licensed scientific corpus.
- The benchmark contains only 20 tasks.
- The simulated user knows the hidden requirements.
- Results depend on the local model, Ollama version, prompts, and hardware.
- The project does not yet implement PDF parsing, retrieval, citation grounding,
  human evaluation, or an LLM judge for question coverage.

