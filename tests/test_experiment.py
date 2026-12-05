from clarify_extract.dataset import convert_size, gold_rows, load_papers, load_tasks
from clarify_extract.graph import CONDITIONS, ClarifyExtractAgent
from clarify_extract.metrics import requirement_coverage, row_correct, size_within_tolerance


def test_handwritten_data_validates_and_gold_is_computable():
    papers = load_papers()
    tasks = load_tasks()
    assert 12 <= len(papers) <= 15
    assert len(tasks) == 20
    assert sum(not task.gap for task in tasks) == 4
    paper_ids = {paper.paper_id for paper in papers}
    assert all(set(task.paper_ids) <= paper_ids for task in tasks)
    assert all(gold_rows(task, papers) for task in tasks)


class FakeOllama:
    def __init__(self):
        self.calls = []

    def chat_json(self, system, user, *, seed=None, temperature=0.0):
        self.calls.append({"system": system, "user": user, "seed": seed})
        if "Return JSON exactly as {\"questions\"" in system:
            return {"questions": ["Which unit should I use?"]}
        if "simulated scientific-paper user" in system:
            return {"answers": ["Report sizes in µm."]}
        return {"rows": []}


def test_conditions_route_through_the_graph():
    task = load_tasks()[0]
    papers = load_papers()[:3]
    for condition, expected_calls in {"none": 1, "rule": 2, "plain": 3, "proactive": 3}.items():
        fake = FakeOllama()
        result = ClarifyExtractAgent(backend="ollama", client=fake).run(task, papers, condition=condition, seed=2)
        assert result.condition == condition
        assert len(fake.calls) == expected_calls
        if condition == "none":
            assert result.questions == []


def test_metric_conversion_tolerance_nulls_and_coverage():
    assert convert_size(0.18, "mm", "µm") == 180
    assert convert_size(920, "nm", "mm") == 0.00092
    assert convert_size(None, None, "µm") is None
    assert size_within_tolerance(100, 100.5)
    assert not size_within_tolerance(100, 102)
    assert size_within_tolerance(None, None)
    assert not size_within_tolerance(None, 1)
    expected = {"paper_id": "P01", "polymer_type": "PE", "particle_size": None, "unit": "µm"}
    assert row_correct(expected, {**expected})
    assert not row_correct(expected, {**expected, "particle_size": 1})
    coverage = requirement_coverage(
        ["Which experiment and unit? Should I keep missing rows from the river site?"],
        ("experiment", "output_unit", "sampling_site_filter", "missing_value_policy"),
    )
    assert all(coverage.values())


def test_all_conditions_are_declared():
    assert CONDITIONS == ("none", "rule", "plain", "proactive")

