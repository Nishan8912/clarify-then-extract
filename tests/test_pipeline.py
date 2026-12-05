from clarify_extract.dataset import apply_spec, gold_rows, load_papers, load_tasks
from clarify_extract.graph import CONDITIONS, ClarifyExtractAgent
from clarify_extract.metrics import (exact_task_correct, normalize_polymer, normalize_unit,
                                     row_scores, score_task, spec_scores, question_mentions_requirement,
                                     leak_count, aggregate_scores)
from clarify_extract.cli import evaluate


def test_data_and_normalization():
    papers, tasks = load_papers(), load_tasks()
    assert len(papers) == 12 and len(tasks) == 20
    assert sum(not task.gap for task in tasks) == 4
    assert all(gold_rows(task, papers) for task in tasks)
    for name, code in (("polyethylene", "PE"), ("polypropylene", "PP"), ("polystyrene", "PS"),
                       ("polyethylene terephthalate", "PET"), ("polyester", "PET"),
                       ("polyvinyl chloride", "PVC"), ("polyamide", "PA"), ("nylon", "PA")):
        assert normalize_polymer(name) == code
    for name, unit in (("micrometers", "µm"), ("micrometres", "µm"), ("um", "µm"),
                       ("μm", "µm"), ("nanometers", "nm"), ("millimeters", "mm")):
        assert normalize_unit(name) == unit


def test_value_compliance_exact_and_spec_scoring():
    gold = [{"paper_id": "P01", "polymer_type": "PE", "particle_size": 0.18,
             "unit": "mm", "experiment": "digestion/recovery"}]
    equivalent = [{**gold[0], "polymer_type": "polyethylene", "particle_size": 180,
                   "unit": "micrometers", "experiment": "accelerated aging"}]
    assert row_scores(equivalent, gold, compliance=False)["f1"] == 1
    assert row_scores(equivalent, gold)["f1"] == 0
    assert not exact_task_correct(equivalent, gold)
    compliant = [{**equivalent[0], "particle_size": 0.1809, "unit": "mm", "experiment": "digestion/recovery"}]
    assert exact_task_correct(compliant, gold)
    assert row_scores(compliant * 2, gold)["correct_rows"] == 1
    hidden = {"experiment": "digestion/recovery", "output_unit": "µm", "polymer_filter": "PET",
              "sampling_site_filter": None, "missing_value_policy": "omit row"}
    inferred = {**hidden, "output_unit": "micrometres", "polymer_filter": "polyester"}
    assert spec_scores(inferred, hidden)["overall"]
    assert not spec_scores({**inferred, "experiment": "accelerated aging"}, hidden)["fields"]["experiment"]


def test_deterministic_spec_application():
    raw = [{"paper_id": "P01", "polymer_type": "polyethylene", "particle_size": 0.18,
            "unit": "mm", "experiment": "digestion/recovery", "sampling_site": "river"},
           {"paper_id": "P01", "polymer_type": "PE", "particle_size": 920,
            "unit": "nm", "experiment": "accelerated aging", "sampling_site": "river"},
           {"paper_id": "P02", "polymer_type": "PE", "particle_size": None,
            "unit": None, "experiment": "digestion/recovery", "sampling_site": "river"}]
    spec = {"experiment": "digestion/recovery", "output_unit": "micrometers",
            "polymer_filter": "PE", "sampling_site_filter": "river", "missing_value_policy": "omit row"}
    assert apply_spec(raw, spec) == [{"paper_id": "P01", "polymer_type": "PE", "particle_size": 180,
                                     "unit": "µm", "experiment": "digestion/recovery", "sampling_site": "river"}]
    assert len(apply_spec(raw, {**spec, "missing_value_policy": "include row with null"})) == 2
    assert apply_spec(raw, {**spec, "sampling_site_filter": "lake"}) == []


class FakeClient:
    def __init__(self):
        self.calls = []

    def chat_json(self, system, user, *, seed=None, temperature=0.0):
        self.calls.append((system, user, seed, temperature))
        if '"questions"' in system:
            return {"questions": ["Which unit?", "Where in the paper?"]}
        if '"requirement_key"' in system:
            return {"requirement_key": "output_unit" if "unit" in user else "none"}
        if '"output_unit"' in system:
            return {"experiment": "digestion/recovery", "output_unit": "µm", "polymer_filter": None,
                    "sampling_site_filter": None, "missing_value_policy": "omit row"}
        return {"rows": []}


def test_fake_client_templating_and_stage_isolation():
    task = load_tasks()[0]
    papers = load_papers()[:4]
    client = FakeClient()
    result = ClarifyExtractAgent("ollama", client).run(task, papers, condition="plain", seed=2,
                                                       pipeline="spec", temperature=0.7)
    assert result.question_classifications[0]["requirement_key"] == "output_unit"
    assert result.user_answers == ["Report particle sizes in µm.", "No preference."]
    assert result.question_classifications[1]["requirement_key"] == "none"
    assert len(client.calls) == 5  # question, two classifications, spec, raw
    assert "What output format (tables, graphs)? -> none" in client.calls[1][0]
    assert "Are these polymers compared in the same run? -> none" in client.calls[1][0]
    assert "Are there specific data missing from the papers? -> none" in client.calls[1][0]
    assert all(call[3] == 0.7 for call in client.calls)
    assert "Papers:" not in client.calls[3][1]
    assert "hidden" not in client.calls[2][1]
    assert result.extraction == []
    assert CONDITIONS == ("none", "rule", "plain", "proactive")
    assert not score_task(task, [], gold_rows(task, papers), result.questions, result.inferred_spec,
                          result.question_classifications)["exact_correct"]


def test_evaluation_seed_temperature(tmp_path):
    single = evaluate("offline", None, ["none"], 1, tmp_path / "single.json")
    multiple = evaluate("offline", None, ["none"], 2, tmp_path / "multiple.json")
    assert single["temperature"] == 0.0
    assert multiple["temperature"] == 0.7
    assert multiple["pipeline"] == "spec"
    assert len(multiple["conditions"]["none"]["seeds"]) == 2


def test_e2e_pipeline_remains_available():
    task = load_tasks()[0]
    client = FakeClient()
    result = ClarifyExtractAgent("ollama", client).run(task, load_papers()[:4],
                                                       condition="none", pipeline="e2e")
    assert result.pipeline == "e2e"
    assert len(client.calls) == 2  # spec inference, then direct extraction
    assert "directly" in client.calls[-1][0]
    assert result.raw_extraction == []


def test_strict_question_examples_and_leak_rate():
    negatives = ("What output format (tables, graphs)?",
                 "Are these polymers compared in the same run?",
                 "Are there specific data missing from the papers?",
                 "What methods did these studies use?")
    assert all(not any(question_mentions_requirement(q, key) for key in (
        "experiment", "output_unit", "polymer_filter", "sampling_site_filter", "missing_value_policy"))
        for q in negatives)
    positives = (("Which experiment or condition should I use?", "experiment"),
                 ("Which unit should I use for particle size?", "output_unit"),
                 ("Which polymer should I include?", "polymer_filter"),
                 ("Which sampling site should I include?", "sampling_site_filter"),
                 ("Should I omit rows with missing values?", "missing_value_policy"))
    assert all(question_mentions_requirement(q, key) for q, key in positives)
    task = load_tasks()[0]
    agent = ClarifyExtractAgent("offline")
    state = {"task": task, "seed": 0, "temperature": 0.7}
    assert all(agent._classify(state, q) == "none" for q in negatives)
    assert all(agent._classify(state, q) == key for q, key in positives)
    classification = [{"question": negatives[0], "requirement_key": "output_unit"},
                      {"question": positives[1][0], "requirement_key": "output_unit"}]
    assert leak_count(classification) == 1
    scores = score_task(task, [], gold_rows(task, load_papers()),
                        [item["question"] for item in classification], task.hidden, classification)
    assert scores["leak_count"] == 1
    assert aggregate_scores([{"scores": scores, "gap": task.gap}])["leak_rate"] == 0.5


def test_simulated_user_blocks_model_key_without_explicit_request():
    class MisclassifyingClient(FakeClient):
        def chat_json(self, system, user, *, seed=None, temperature=0.0):
            return {"requirement_key": "output_unit"}

    task = load_tasks()[0]
    question = "What output format (tables, graphs)?"
    state = {"task": task, "seed": 0, "temperature": 0.7, "questions": [question]}
    result = ClarifyExtractAgent("ollama", MisclassifyingClient())._user(state)
    item = result["question_classifications"][0]
    assert item["model_requirement_key"] == "output_unit"
    assert item["requirement_key"] == "none"
    assert result["user_answers"] == ["No preference."]
    assert leak_count(result["question_classifications"]) == 1
