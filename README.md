# Clarify-then-extract

A small LangGraph + Ollama experiment testing whether asking targeted questions
improves scientific-paper extraction. The motivating idea is the proactive
information-gathering setting described by [Huang et al. (2025), *Teaching
Language Models To Gather Information Proactively*](https://aclanthology.org/2025.findings-emnlp.843/): a model should identify information that is missing from a request and elicit it before producing an answer.

Here the task is deliberately concrete: extract polymer type and particle size
from microplastics papers when the user may not have specified the experiment,
units, filters, or missing-value policy.

## Question

Does clarification improve extraction accuracy, and does proactive questioning
beat ordinary clarification? The experiment compares four conditions:

1. **none** — no questions; go directly to extraction.
2. **rule** — deterministic regex/rule questions.
3. **plain** — an Ollama model asks up to three questions when anything is
   unclear.
4. **proactive** — an Ollama model is explicitly told to look for missing
   experiment, unit, sample/polymer, paper/site, and missing-value constraints.

At the question stage, the model sees only the request and paper titles—not the
paper text. A separate simulated-user call receives hidden requirements and
answers only the questions that were asked. The extractor then receives the
request, paper text, and clarification transcript.

## Setup

Requirements:

- Python 3.11 or newer
- [Ollama](https://ollama.com/)
- `llama3.1:8b` and/or `qwen2.5:7b` downloaded locally

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
ollama serve
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

The Ollama defaults are `http://localhost:11434` and `llama3.1:8b`; override
them with `OLLAMA_HOST` and `OLLAMA_MODEL`. Runtime and test dependency files
are also available as `requirements.txt` and `requirements-dev.txt`.

## Run one task

The offline backend is a deterministic test double and does not claim to model
LLM behavior:

```bash
python -m clarify_extract.cli run \
  --task T01 \
  --backend offline \
  --condition proactive
```

An Ollama-backed run uses the same LangGraph workflow:

```bash
python -m clarify_extract.cli run \
  --task T01 \
  --backend ollama \
  --model llama3.1:8b \
  --condition proactive \
  --seed 0
```

## Run the full evaluation

The requested three-seed, all-condition evaluations are:

```bash
python -m clarify_extract.cli evaluate \
  --backend ollama \
  --model llama3.1:8b \
  --condition all \
  --seeds 3 \
  --output results/llama3.1-8b.json

python -m clarify_extract.cli evaluate \
  --backend ollama \
  --model qwen2.5:7b \
  --condition all \
  --seeds 3 \
  --output results/qwen2.5-7b.json

python -m clarify_extract.cli summarize \
  results/llama3.1-8b.json \
  results/qwen2.5-7b.json
```

Temperature is 0 by default. The seed is passed to Ollama so repeated runs can
be summarized with a mean and sample standard deviation. Each JSON report keeps
per-task questions, simulated-user answers, extraction, gold rows, and scores.

## Dataset

The handwritten dataset is in `data/papers.json` and `data/tasks.json`:

- 12 short, synthetic but intentionally tricky paper texts;
- polymer type and sampling site for every paper;
- digestion/recovery and accelerated-aging measurements, with mixed units;
- distractor numbers such as filter sizes, sample masses, and temperatures;
- table-like text in multiple papers;
- missing measurements in multiple papers;
- exactly 20 tasks, each using a different 3–5-paper subset;
- exactly four fully specified tasks with `gap: false`.

Gold rows are computed from the structured measurements, hidden filters, unit
conversion, and missing-value policy. The text itself is what the Ollama
extractor sees.

## Metrics

The evaluator reports per condition and model:

- exact task accuracy;
- row-level precision, recall, and F1;
- mean questions per task;
- unnecessary-question rate on `gap: false` tasks;
- requirement coverage using documented keyword mappings for experiment, unit,
  polymer filter, sampling-site filter, and missing-value policy.

A row is correct when its paper ID, polymer, and unit match and its numeric size
is within 1% relative tolerance. Null values are scored according to the gold
missing-value policy.

## Results

These values come from the completed commands above: 20 tasks, four conditions,
and three seeds per model. Values are mean ± sample standard deviation across
seeds. In these runs, all reported standard deviations were 0.000.

| model | condition | exact acc | row F1 | mean questions | unnecessary-question rate | coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama3.1:8b | none | 0.050 ± 0.000 | 0.065 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| llama3.1:8b | rule | 0.050 ± 0.000 | 0.062 ± 0.000 | 1.800 ± 0.000 | 0.500 ± 0.000 | 0.360 ± 0.000 |
| llama3.1:8b | plain | 0.050 ± 0.000 | 0.048 ± 0.000 | 2.550 ± 0.000 | 1.000 ± 0.000 | 0.460 ± 0.000 |
| llama3.1:8b | proactive | 0.050 ± 0.000 | 0.071 ± 0.000 | 3.000 ± 0.000 | 1.000 ± 0.000 | 0.640 ± 0.000 |
| qwen2.5:7b | none | 0.100 ± 0.000 | 0.110 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| qwen2.5:7b | rule | 0.150 ± 0.000 | 0.150 ± 0.000 | 1.800 ± 0.000 | 0.500 ± 0.000 | 0.360 ± 0.000 |
| qwen2.5:7b | plain | 0.100 ± 0.000 | 0.125 ± 0.000 | 2.800 ± 0.000 | 1.000 ± 0.000 | 0.500 ± 0.000 |
| qwen2.5:7b | proactive | 0.100 ± 0.000 | 0.146 ± 0.000 | 1.300 ± 0.000 | 1.000 ± 0.000 | 0.520 ± 0.000 |

### Question examples

The following are copied from seed 0 records in the completed evaluation JSONs.
They illustrate that the prompts change the kinds of questions asked, but do
not by themselves establish better extraction:

1. **llama3.1:8b, T01** — plain asked “What is the unit of measurement for
   particle size?”; proactive asked “What units would you like the particle
   size to be in (e.g. micrometers, nanometers)?”
2. **llama3.1:8b, T02** — plain asked “What units are the particle sizes
   measured in?”; proactive asked “Which papers count for PP particles?”
3. **qwen2.5:7b, T10** — plain asked “Which specific sections or tables in the
   papers should we focus on for the accelerated aging data?”; proactive asked
   “Which specific accelerated aging conditions should be used for the polymers
   P04, P08, and P11?”

On this small synthetic benchmark, clarification did not improve exact accuracy
for llama3.1:8b and only the rule condition improved exact accuracy for
qwen2.5:7b. Proactive questioning did improve row F1 and requirement coverage
relative to plain questioning for both models, but the exact-task results are
too weak to support a deployment or SOP recommendation.

## Tests

Tests do not require Ollama:

```bash
pytest
python -m clarify_extract.cli evaluate \
  --backend offline \
  --condition all \
  --seeds 3 \
  --output /tmp/offline-all.json
python -m clarify_extract.cli summarize /tmp/offline-all.json
```

The suite validates handwritten data, gold-row computation, unit conversion,
relative tolerance and null handling, coverage mapping, and routing for all
four graph conditions using a fake Ollama client. GitHub Actions runs the tests
on Python 3.11 and 3.12.

## Limitations

- The paper texts are synthetic and are not a substitute for a licensed
  literature corpus or PDF parsing.
- Twenty tasks are a small pilot, not a statistically strong benchmark.
- The simulated user knows the hidden requirements, which is useful for a
  controlled comparison but unlike a real user.
- Local small-model output depends on model version, prompt, runtime, and seed.
- The experiment does not yet use citation-span grounding, retrieval, a human
  user study, or an LLM judge for question coverage.

