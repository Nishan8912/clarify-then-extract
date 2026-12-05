from clarify_extract.cli import _correct, _expected
from clarify_extract.dataset import make_papers, make_tasks
from clarify_extract.graph import ClarifyExtractAgent


def test_clarification_recovers_hidden_experiment_and_unit():
    papers = make_papers()
    task = make_tasks()[10]  # accelerated-aging task
    agent = ClarifyExtractAgent(backend="offline")
    baseline = agent.run(task, papers, with_clarification=False)
    clarified = agent.run(task, papers, with_clarification=True)
    expected = _expected(task, papers)
    assert not _correct(baseline.extraction, expected)
    assert _correct(clarified.extraction, expected)
    assert len(clarified.questions) <= 3


def test_dataset_has_twenty_tasks():
    assert len(make_tasks()) == 20


class FakeOllama:
    def __init__(self):
        self.calls = []

    def chat_json(self, system, user):
        self.calls.append((system, user))
        if "simulated scientific-paper user" in system:
            return {"answers": ["Use digestion/recovery.", "Report particle size in µm."]}
        return {
            "rows": [
                {
                    "paper_id": "MP-001",
                    "polymer_type": "PE",
                    "particle_size": 120,
                    "unit": "µm",
                    "experiment": "digestion/recovery",
                }
            ]
        }


def test_ollama_backend_uses_simulated_user_and_extractor():
    task = make_tasks()[0]
    fake = FakeOllama()
    agent = ClarifyExtractAgent(backend="ollama", client=fake)
    result = agent.run(task, make_papers()[:1], with_clarification=True)
    assert result.extraction[0]["paper_id"] == "MP-001"
    assert len(fake.calls) == 2

