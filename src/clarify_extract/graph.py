from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from .models import AgentResult, Paper, Task
from .ollama_client import OllamaClient

try:
    from langgraph.graph import END, StateGraph
except ImportError:  # pragma: no cover - exercised only before dependency installation
    END = "__end__"
    StateGraph = None


class GraphState(TypedDict, total=False):
    task: Task
    papers: list[Paper]
    questions: list[str]
    user_answers: list[str]
    extraction: list[dict[str, Any]]
    clarified: bool
    backend: str
    with_clarification: bool


class ClarifyExtractAgent:
    """Clarify a scientific request, then extract structured rows."""

    def __init__(self, backend: str = "offline", client: OllamaClient | None = None):
        if backend not in {"offline", "ollama"}:
            raise ValueError("backend must be 'offline' or 'ollama'")
        self.backend = backend
        self.client = client or OllamaClient()
        self._graph = self._build_graph() if StateGraph else None

    def _build_graph(self):
        graph = StateGraph(GraphState)
        graph.add_node("inspect", self._inspect)
        graph.add_node("simulate_user", self._simulate_user)
        graph.add_node("extract", self._extract)
        graph.set_entry_point("inspect")
        graph.add_conditional_edges(
            "inspect",
            lambda state: "simulate_user" if state.get("with_clarification", True) else "extract",
        )
        graph.add_edge("simulate_user", "extract")
        graph.add_edge("extract", END)
        return graph.compile()

    def run(self, task: Task, papers: list[Paper], with_clarification: bool = True) -> AgentResult:
        initial: GraphState = {
            "task": task,
            "papers": papers,
            "questions": [],
            "user_answers": [],
            "extraction": [],
            "clarified": with_clarification,
            "backend": self.backend,
            "with_clarification": with_clarification,
        }
        final = self._graph.invoke(initial) if self._graph else self._fallback(initial)
        return AgentResult(
            task_id=task.task_id,
            questions=final.get("questions", []),
            user_answers=final.get("user_answers", []),
            extraction=final.get("extraction", []),
            clarified=with_clarification,
            backend=self.backend,
        )

    def _fallback(self, state: GraphState) -> GraphState:
        state = self._inspect(state)
        if state.get("with_clarification"):
            state = self._simulate_user(state)
        return self._extract(state)

    def _inspect(self, state: GraphState) -> GraphState:
        task = state["task"]
        request = task.request.lower()
        questions: list[str] = []
        if not any(word in request for word in ("experiment", "recovery", "aging")):
            questions.append("Which experiment or measurement should I use when a paper reports more than one?")
        if not re.search(r"\b(µm|um|micromet(?:er|re)|nm|nanomet(?:er|re))\b", request):
            questions.append("Which unit should I use for particle size: micrometres (µm) or nanometres (nm)?")
        if "one row per paper" not in request and "each paper" not in request:
            questions.append("Should I return one row per paper or one row for every reported measurement?")
        state["questions"] = questions[:3]
        return state

    def _simulate_user(self, state: GraphState) -> GraphState:
        task = state["task"]
        if self.backend == "offline":
            answers = []
            for question in state.get("questions", []):
                lower = question.lower()
                if "experiment" in lower or "measurement" in lower:
                    answers.append(f"Use the {task.hidden_experiment} experiment.")
                elif "unit" in lower:
                    answers.append(f"Report particle size in {task.hidden_unit}.")
                else:
                    answers.append(f"Use {task.hidden_granularity}.")
            state["user_answers"] = answers
            return state

        prompt = json.dumps(
            {"hidden_requirements": task.hidden_answers, "questions": state.get("questions", [])},
            ensure_ascii=False,
        )
        result = self.client.chat_json(
            "You are a simulated scientific-paper user. Answer each question using the hidden requirements. Return JSON: {\"answers\": [string]}. Do not add questions.",
            prompt,
        )
        state["user_answers"] = [str(answer) for answer in result.get("answers", [])]
        return state

    def _extract(self, state: GraphState) -> GraphState:
        if self.backend == "offline":
            state["extraction"] = self._offline_extract(state)
            return state

        task = state["task"]
        context = "\n".join(f"{paper.paper_id}: {paper.text}" for paper in state["papers"])
        transcript = "\n".join(
            f"Q: {question}\nA: {answer}"
            for question, answer in zip(state.get("questions", []), state.get("user_answers", []))
        )
        result = self.client.chat_json(
            "You extract scientific data. Return JSON exactly as {\"rows\": [{\"paper_id\": string, \"polymer_type\": string, \"particle_size\": number, \"unit\": string, \"experiment\": string}]}. Use only evidence in the papers. Apply the clarification transcript when present.",
            f"Request: {task.request}\nClarification transcript:\n{transcript}\nPapers:\n{context}",
        )
        state["extraction"] = list(result.get("rows", []))
        return state

    def _offline_extract(self, state: GraphState) -> list[dict[str, Any]]:
        task = state["task"]
        experiment = "digestion/recovery"
        unit = "µm"
        transcript = " ".join(state.get("user_answers", [])).lower()
        request = task.request.lower()
        if "aging" in request or "aging" in transcript:
            experiment = "accelerated aging"
        if "nm" in transcript or "nanomet" in transcript:
            unit = "nm"
        rows: list[dict[str, Any]] = []
        for paper in state["papers"]:
            measurement = next(item for item in paper.measurements if item.experiment == experiment)
            value = measurement.particle_size
            source_unit = measurement.unit
            if unit != source_unit:
                value = value * 1000 if source_unit == "µm" and unit == "nm" else value / 1000
            rows.append(
                {
                    "paper_id": paper.paper_id,
                    "polymer_type": measurement.polymer_type,
                    "particle_size": value,
                    "unit": unit,
                    "experiment": experiment,
                }
            )
        return rows

