# clarify-then-extract

LangGraph and Ollama implementation for extracting structured information from
scientific papers after resolving underspecified user requests.

## Overview

The experiment evaluates whether clarifying questions improve extraction of
microplastics measurements. Requests may omit the experiment, output units,
polymer or site filters, and the policy for missing measurements. A question
generator receives the request and paper titles. A simulated user answers only
the requirement asked about. A separate model call infers a five-field
specification from the request and transcript. The extractor reads paper text
and emits raw measurements; deterministic code applies the specification.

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
  --output results/llama3.1-8b-spec.json
```

Summarize one or more result files:

```bash
python -m clarify_extract.cli summarize \
  results/llama3.1-8b-spec.json \
  results/qwen2.5-7b-spec.json
```

The default `--pipeline spec` separates raw extraction from specification
application. Use `--pipeline e2e` for the previous direct extractor. Runs with
`--seeds 1` use temperature 0; runs with `--seeds > 1` use temperature 0.7 and
pass each seed to Ollama. Aggregate values are mean ± sample standard deviation
across seeds.

Sample 30 logged question/answer pairs for manual checking:

```bash
python scripts/sample_qa.py results/llama3.1-8b-spec.json results/qwen2.5-7b-spec.json \
  --output results/question-answer-sample.csv
```

The script leaves `manual_ok` blank; the committed sample records the manual
audit described below.

## Experimental conditions

| Condition | Description |
| --- | --- |
| `none` | Extract without asking questions. |
| `rule` | Ask questions using deterministic rules. |
| `plain` | Ask an Ollama model to ask up to three questions when the request is unclear. |
| `proactive` | Ask an Ollama model to identify missing experiment, unit, filter, paper/site, and missing-value requirements. |

The question stage receives the request and paper titles. For each question, a
short model call proposes the requested hidden-requirement key (or `none`). A
conservative keyword check rejects proposed keys when the question does not
explicitly request that requirement. The report logs both keys. A fixed
template supplies only the accepted key's answer; `none` receives “No
preference.” The spec inference stage sees the request and transcript without
paper text. The raw extractor reads the request and paper text, then
deterministic code applies the inferred filters, unit conversion, and policy
for missing measurements. Per-task reports retain classifications, spec, raw
rows, and final rows.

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

- overall spec accuracy (all five fields correct) and per-field accuracy;
- value F1: matched paper ID and normalized polymer, with size within 1% after
  converting both values to nm;
- compliance F1: value match plus requested output unit and experiment label;
- exact task accuracy: all final rows match under compliance scoring;
- mean questions per task;
- unnecessary-question rate on `gap: false` tasks;
- leak rate: the share of all questions for which the model proposed a
  requirement key that the keyword check rejected;
- requirement coverage for experiment, output unit, polymer filter, sampling
  site, and missing-value policy.

The row metrics use micro-averaged precision and recall across tasks. Duplicate
predictions cannot match the same gold row twice. Two null values match for the
value criterion; the missing-value policy controls whether the row is present.
The keyword check is a conservative diagnostic and answer guard, not a manual
assessment of whether a question truly requested a requirement.

## Results

With two open 7–8B models, model-generated questions covered at most 0.123 of
the five requirement fields on average after the answer guard and did not
consistently improve exact accuracy over asking nothing. A deterministic
requirements checklist raised mean exact accuracy from 0.483–0.500 to
0.633–0.667. On this small synthetic benchmark, prompting alone did not
reliably produce useful clarification.

The spec-pipeline results below use 20 tasks, four conditions, and three seeds
per model at temperature 0.7. Values are mean ± sample standard deviation
across seeds. The prior end-to-end results are not comparable because the
pipeline, scoring, and temperature changed.

| Model | Condition | Spec accuracy | Experiment | Unit | Polymer | Site | Missing policy | Value F1 | Compliance F1 | Exact accuracy | Mean questions | Unnecessary rate | Coverage | Leak rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama3.1:8b | none | 0.617 ± 0.076 | 0.983 ± 0.029 | 0.700 ± 0.087 | 0.883 ± 0.029 | 0.950 ± 0.000 | 0.950 ± 0.000 | 0.754 ± 0.092 | 0.560 ± 0.035 | 0.483 ± 0.058 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| llama3.1:8b | rule | 0.883 ± 0.029 | 0.900 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.029 | 1.000 ± 0.000 | 0.772 ± 0.031 | 0.772 ± 0.031 | 0.667 ± 0.058 | 2.100 ± 0.000 | 0.500 ± 0.000 | 0.390 ± 0.052 | 0.000 ± 0.000 |
| llama3.1:8b | plain | 0.650 ± 0.050 | 0.867 ± 0.029 | 0.767 ± 0.029 | 0.967 ± 0.029 | 0.950 ± 0.000 | 0.917 ± 0.029 | 0.726 ± 0.089 | 0.624 ± 0.117 | 0.517 ± 0.126 | 2.750 ± 0.132 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.447 ± 0.107 |
| llama3.1:8b | proactive | 0.467 ± 0.058 | 0.883 ± 0.126 | 0.733 ± 0.058 | 0.817 ± 0.076 | 0.883 ± 0.029 | 0.933 ± 0.029 | 0.630 ± 0.143 | 0.457 ± 0.068 | 0.350 ± 0.050 | 1.017 ± 0.551 | 0.167 ± 0.289 | 0.043 ± 0.012 | 0.368 ± 0.166 |
| qwen2.5:7b | none | 0.717 ± 0.058 | 0.900 ± 0.000 | 0.767 ± 0.058 | 0.983 ± 0.029 | 1.000 ± 0.000 | 0.950 ± 0.000 | 0.820 ± 0.038 | 0.706 ± 0.068 | 0.500 ± 0.087 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| qwen2.5:7b | rule | 0.850 ± 0.000 | 0.850 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.802 ± 0.013 | 0.802 ± 0.013 | 0.633 ± 0.029 | 2.100 ± 0.000 | 0.500 ± 0.000 | 0.420 ± 0.000 | 0.000 ± 0.000 |
| qwen2.5:7b | plain | 0.650 ± 0.087 | 0.850 ± 0.000 | 0.767 ± 0.029 | 0.900 ± 0.087 | 0.983 ± 0.029 | 0.950 ± 0.000 | 0.774 ± 0.022 | 0.705 ± 0.030 | 0.483 ± 0.058 | 2.000 ± 0.132 | 1.000 ± 0.000 | 0.017 ± 0.012 | 0.343 ± 0.032 |
| qwen2.5:7b | proactive | 0.533 ± 0.029 | 0.850 ± 0.000 | 0.767 ± 0.029 | 0.883 ± 0.076 | 0.900 ± 0.050 | 0.933 ± 0.029 | 0.744 ± 0.054 | 0.673 ± 0.042 | 0.417 ± 0.029 | 2.867 ± 0.058 | 1.000 ± 0.000 | 0.123 ± 0.006 | 0.454 ± 0.026 |

The `rule` condition had the highest mean exact accuracy for both models
(0.667 for llama and 0.633 for qwen). `Plain` and `proactive` did not consistently
improve exact accuracy over `none`. The model proposed unsupported requirement
keys for 0.343–0.454 of qwen questions and 0.368–0.447 of llama questions in
the two LLM question conditions; the guard returned `none` for those proposals.
On the four fully specified (`gap: false`) tasks, `plain` asked at least one
unnecessary question every time for both models. `Rule` did so half the time;
`proactive` did so on 0.167 of llama runs and all qwen runs. These rates use 12
runs per model and condition (four tasks × three seeds).

On a 30-pair manual audit, the simulated user's answers were correct for 27/30.
Here, “correct” means the answer supplied the requested hidden requirement, or
withheld it with “No preference” when the question did not request one. The
three misses were questions about exclusion exceptions, null-handling guidance,
and polymer/site reporting requirements that received “No preference.”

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

Tests cover data validation, polymer and unit normalization, spec scoring,
deterministic spec application, row matching, and simulated-user templates
using a fake Ollama client. GitHub Actions runs the tests on Python 3.11 and
3.12.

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
scripts/sample_qa.py     manual question/answer audit sample
```

## Limitations

- The papers are synthetic and do not replace a licensed scientific corpus.
- The benchmark contains only 20 tasks.
- The simulated user knows the hidden requirements.
- The rule checklist was written with knowledge of the five requirement types,
  so its advantage is partly by design.
- Question classification is imperfect. The guard blocks model proposals that
  fail its keyword check, but the check can also reject useful questions or
  accept questions that merely resemble a request for a requirement. The
  30-pair sample is provided for manual review.
- All three audit misses were plain-condition questions rejected by an overly
  strict guard, so scores for LLM-generated questions may be underestimated.
- Results depend on the local model, Ollama version, prompts, and hardware.
- The project does not yet implement PDF parsing, retrieval, citation grounding,
  human evaluation, or an LLM judge for question coverage.

