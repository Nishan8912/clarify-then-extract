# Clarify-then-extract for scientific papers

This project is a small research prototype for a common failure mode in scientific information extraction: a request can be syntactically clear but underspecified. For example, “extract polymer type and particle size” does not say which experiment to use when a paper reports several measurements, or whether particle size should be reported in µm or nm.

The agent uses a LangGraph workflow:

```text
request + papers → detect missing constraints → ask 1–3 questions
                                      ↓
                           simulated user answers
                                      ↓
                              structured extraction
```

The simulated user has hidden requirements. This makes it possible to compare extraction with clarification against a no-clarification baseline without giving the extractor the answer in advance.

## Quickstart

The project is designed for a local [Ollama](https://ollama.com/) server.

```bash
ollama serve
ollama pull llama3.1:8b

python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

# Reproducible smoke test; does not need Ollama.
python -m clarify_extract.cli evaluate --backend offline

# Run the same 20-task evaluation with Ollama.
python -m clarify_extract.cli evaluate --backend ollama --model llama3.1:8b

# Inspect one task interactively.
python -m clarify_extract.cli run --task T01 --backend ollama
```

Set `OLLAMA_HOST` and `OLLAMA_MODEL` to override the defaults. The Ollama client uses `/api/chat` and requests JSON output.

## Evaluation

The included fixture contains ten synthetic microplastics-paper records. Each record has two measurements: a digestion/recovery measurement in µm and an accelerated-aging measurement in nm. The twenty tasks contain ten requests for each experiment. The requests deliberately omit at least one important constraint.

The evaluator reports exact row accuracy for two conditions:

1. **No clarification:** extraction uses the request only and falls back to recovery/µm when the request is ambiguous.
2. **Clarification:** the agent asks up to three questions, the simulated user answers from hidden task requirements, and extraction uses the resulting transcript.

The current deterministic smoke test gives:

| condition | exact accuracy |
| --- | ---: |
| no clarification | 10/20 (50%) |
| clarification | 20/20 (100%) |

This is an implementation check, not a scientific claim about Ollama. The offline extractor has access to structured fixture metadata by design; use the Ollama backend for the model-based experiment.

The offline backend is deterministic and exists for development and regression tests. It is not a claim about LLM performance. Run the Ollama backend to obtain the model-based result for the model and prompt version you are studying. Results are written to `results/evaluation.json`.

## Limitations

- The paper texts are compact synthetic fixtures, not a literature corpus.
- Twenty tasks are useful for a smoke-test evaluation, not a statistically strong benchmark.
- Exact-match accuracy treats a wrong unit or experiment as an incorrect row, even when the numeric value happens to be right.
- The simulated user is an oracle over hidden requirements; a real user may misunderstand a question or provide incomplete answers.
- The Ollama result depends on model, prompt, context length, and local sampling settings.
- This prototype does not yet perform PDF parsing, citation-span grounding, duplicate resolution, or confidence calibration.

## Layout

```text
src/clarify_extract/
  cli.py          command-line entry point
  dataset.py      synthetic papers, hidden requirements, and 20 tasks
  graph.py        LangGraph workflow and offline fallback
  ollama_client.py  small Ollama HTTP client
  models.py       shared dataclasses and JSON helpers
```

## Research question

Does asking a few targeted clarification questions improve structured extraction accuracy when scientific requests omit experiment scope or units? The intended result is an honest comparison, including the possibility that clarification adds no benefit or introduces errors.

