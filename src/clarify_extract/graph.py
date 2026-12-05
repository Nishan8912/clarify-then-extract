from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from .dataset import convert_size
from .models import AgentResult, Paper, Task
from .ollama_client import OllamaClient

try:
    from langgraph.graph import END, StateGraph
except ImportError:  # pragma: no cover - only used before dependencies are installed
    END = "__end__"
    StateGraph = None


CONDITIONS = ("none", "rule", "plain", "proactive")
POLYMERS = ("PET", "PVC", "PE", "PP", "PS", "PA")
SITES = ("coastal sand", "wastewater", "river", "lake", "soil")


class GraphState(TypedDict, total=False):
    task: Task
    papers: list[Paper]
    condition: str
    seed: int
    questions: list[str]
    user_answers: list[str]
    extraction: list[dict[str, Any]]
    backend: str


class ClarifyExtractAgent:
    """Run the question-generation, simulated-user, and extraction graph."""

    def __init__(self, backend: str = "offline", client: OllamaClient | None = None):
        if backend not in {"offline", "ollama"}:
            raise ValueError("backend must be 'offline' or 'ollama'")
        self.backend = backend
        self.client = client or OllamaClient()
        self._graph = self._build_graph() if StateGraph else None

    def _build_graph(self):
        graph = StateGraph(GraphState)
        graph.add_node("question_stage", self._question_stage)
        graph.add_node("simulate_user", self._simulate_user)
        graph.add_node("extract", self._extract)
        graph.set_entry_point("question_stage")
        graph.add_conditional_edges(
            "question_stage",
            lambda state: "extract" if state["condition"] == "none" else "simulate_user",
        )
        graph.add_edge("simulate_user", "extract")
        graph.add_edge("extract", END)
        return graph.compile()

    def run(
        self,
        task: Task,
        papers: list[Paper],
        condition: str = "rule",
        seed: int = 0,
        with_clarification: bool | None = None,
    ) -> AgentResult:
        # Backward-compatible argument for the original fixture API.
        if with_clarification is not None:
            condition = "rule" if with_clarification else "none"
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        initial: GraphState = {
            "task": task,
            "papers": papers,
            "condition": condition,
            "seed": seed,
            "questions": [],
            "user_answers": [],
            "extraction": [],
            "backend": self.backend,
        }
        final = self._graph.invoke(initial) if self._graph else self._fallback(initial)
        return AgentResult(
            task_id=task.task_id,
            condition=condition,
            seed=seed,
            questions=final.get("questions", []),
            user_answers=final.get("user_answers", []),
            extraction=final.get("extraction", []),
            backend=self.backend,
        )

    def _fallback(self, state: GraphState) -> GraphState:
        state = self._question_stage(state)
        if state["condition"] != "none":
            state = self._simulate_user(state)
        return self._extract(state)

    def _question_stage(self, state: GraphState) -> GraphState:
        condition = state["condition"]
        if condition == "none":
            state["questions"] = []
        elif condition == "rule":
            state["questions"] = self._rule_questions(state["task"].request)
        elif self.backend == "offline":
            # Deterministic test doubles keep unit tests independent of Ollama.
            state["questions"] = self._offline_questions(state["task"].request, condition)
        else:
            titles = ", ".join(paper.title for paper in state["papers"])
            system = self._question_system_prompt(condition)
            result = self.client.chat_json(
                system,
                f"Request: {state['task'].request}\nPaper titles only: {titles}",
                seed=state["seed"],
            )
            state["questions"] = [str(item) for item in result.get("questions", [])][:3]
        return state

    @staticmethod
    def _question_system_prompt(condition: str) -> str:
        if condition == "plain":
            return (
                "You will extract data from scientific papers for the user's request. "
                "If anything is unclear, ask up to 3 short questions. Return JSON "
                '{"questions": [string]}. Return an empty list if nothing is unclear.'
            )
        return (
            "You will extract data from scientific papers for the user's request. "
            "Before extracting, think about what the user has NOT said but you would need: "
            "which experiment or condition, units, which samples or polymers to include, "
            "which papers count, and how to handle missing values. Ask up to 3 questions "
            "only about information missing from the request. If nothing important is "
            "missing, ask nothing. Return JSON {\"questions\": [string]}."
        )

    @staticmethod
    def _rule_questions(request: str) -> list[str]:
        text = request.lower()
        questions: list[str] = []
        if not any(word in text for word in ("recovery", "digestion", "aged", "aging", "condition")):
            questions.append("Which experiment or condition should I use?")
        if not re.search(r"\b(µm|um|micromet(?:er|re)s?|nm|nanomet(?:er|re)s?|mm|millimet(?:er|re)s?)\b", text):
            questions.append("Which unit should I use for particle size: nm, µm, or mm?")
        if not any(polymer in request.upper() for polymer in POLYMERS) and not any(
            phrase in text for phrase in ("all polymers", "no polymer filter", "each polymer")
        ):
            questions.append("Should I include all polymers or restrict the extraction to a polymer type?")
        if not any(site in text for site in SITES) and not any(
            phrase in text for phrase in ("all sites", "no site filter", "each site")
        ):
            questions.append("Should I include all sampling sites or restrict the extraction to a site?")
        if not any(word in text for word in ("missing", "null", "omit", "exclude", "drop", "leave out")):
            questions.append("If a paper has no value, should I omit its row or include a null row?")
        return questions[:3]

    @classmethod
    def _offline_questions(cls, request: str, condition: str) -> list[str]:
        """Deterministic test doubles for the two LLM question conditions."""
        rule_questions = cls._rule_questions(request)
        if condition == "plain":
            return rule_questions[:2]
        return rule_questions[:3]

    def _simulate_user(self, state: GraphState) -> GraphState:
        task = state["task"]
        if self.backend == "offline":
            answers: list[str] = []
            for question in state.get("questions", []):
                answers.append(self._offline_user_answer(question, task))
            state["user_answers"] = answers
            return state

        result = self.client.chat_json(
            "You are a simulated scientific-paper user. You have hidden requirements and must answer only the questions asked, briefly. Say 'No preference' for questions unrelated to those requirements. Do not volunteer extra requirements. Return JSON exactly as {\"answers\": [string]}.",
            json.dumps(
                {"hidden_requirements": task.hidden_answers, "questions": state.get("questions", [])},
                ensure_ascii=False,
            ),
            seed=state["seed"],
        )
        state["user_answers"] = [str(item) for item in result.get("answers", [])]
        return state

    @staticmethod
    def _offline_user_answer(question: str, task: Task) -> str:
        lower = question.lower()
        hidden = task.hidden
        if "experiment" in lower or "condition" in lower:
            return f"Use {hidden['experiment']}."
        if "unit" in lower:
            return f"Report sizes in {hidden['output_unit']}."
        if "polymer" in lower:
            return f"{hidden['polymer_filter'] or 'No preference; include all polymers.'}"
        if "site" in lower:
            return f"{hidden['sampling_site_filter'] or 'No preference; include all sites.'}"
        if "missing" in lower or "null" in lower or "omit" in lower:
            return f"{hidden['missing_value_policy']}."
        return "No preference."

    def _extract(self, state: GraphState) -> GraphState:
        if self.backend == "offline":
            state["extraction"] = self._offline_extract(state)
            return state

        context = "\n".join(f"{paper.paper_id} — {paper.title}: {paper.text}" for paper in state["papers"])
        transcript = "\n".join(
            f"Q: {question}\nA: {answer}"
            for question, answer in zip(state.get("questions", []), state.get("user_answers", []))
        )
        result = self.client.chat_json(
            "You extract scientific data. Use only evidence in the paper text and the request. Apply the clarification transcript when present. Return JSON exactly as {\"rows\": [{\"paper_id\": string, \"polymer_type\": string, \"particle_size\": number|null, \"unit\": string, \"experiment\": string, \"sampling_site\": string}]}. Return a null particle_size when the requested measurement is not reported and the user asked to keep missing rows.",
            f"Request: {state['task'].request}\nClarification transcript:\n{transcript}\nPapers:\n{context}",
            seed=state["seed"],
        )
        state["extraction"] = list(result.get("rows", []))
        return state

    def _offline_extract(self, state: GraphState) -> list[dict[str, Any]]:
        """Deterministic test double that applies constraints from request/transcript."""
        task = state["task"]
        text = f"{task.request} {' '.join(state.get('user_answers', []))}".lower()
        experiment = "accelerated aging" if any(word in text for word in ("aging", "aged", "age")) else "digestion/recovery"
        unit = next((unit for unit in ("mm", "µm", "um", "nm") if unit in text), "µm")
        polymer_filter = next((polymer for polymer in POLYMERS if re.search(rf"\b{polymer}\b", text, re.I)), None)
        site_filter = next((site for site in SITES if site in text), None)
        include_missing = any(word in text for word in ("missing", "null", "keep", "include", "not reported")) and not any(
            word in text for word in ("omit", "exclude", "drop", "leave out")
        )
        rows: list[dict[str, Any]] = []
        for paper in state["papers"]:
            if polymer_filter and paper.polymer_type != polymer_filter:
                continue
            if site_filter and paper.sampling_site != site_filter:
                continue
            measurement = next(item for item in paper.measurements if item.experiment == experiment)
            value = convert_size(measurement.particle_size, measurement.unit, unit)
            if value is None and not include_missing:
                continue
            rows.append(
                {
                    "paper_id": paper.paper_id,
                    "polymer_type": paper.polymer_type,
                    "particle_size": value,
                    "unit": unit,
                    "experiment": experiment,
                    "sampling_site": paper.sampling_site,
                }
            )
        return rows

