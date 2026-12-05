from __future__ import annotations

import re
from typing import Any, TypedDict

from .dataset import apply_spec
from .models import AgentResult, Paper, Task
from .ollama_client import OllamaClient

try:
    from langgraph.graph import END, StateGraph
except ImportError:  # pragma: no cover
    END, StateGraph = "__end__", None

CONDITIONS = ("none", "rule", "plain", "proactive")
PIPELINES = ("spec", "e2e")
SPEC_KEYS = ("experiment", "output_unit", "polymer_filter", "sampling_site_filter", "missing_value_policy")
SITES = ("coastal sand", "wastewater", "river", "lake", "soil")
POLYMERS = ("PET", "PVC", "PE", "PP", "PS", "PA")


class GraphState(TypedDict, total=False):
    task: Task
    papers: list[Paper]
    condition: str
    pipeline: str
    seed: int
    temperature: float
    questions: list[str]
    user_answers: list[str]
    question_classifications: list[dict[str, str]]
    inferred_spec: dict[str, Any]
    raw_extraction: list[dict[str, Any]]
    extraction: list[dict[str, Any]]


class ClarifyExtractAgent:
    def __init__(self, backend: str = "offline", client: OllamaClient | None = None):
        if backend not in ("offline", "ollama"):
            raise ValueError("unknown backend")
        self.backend = backend
        self.client = client or OllamaClient()
        self.raw_cache: dict[tuple[str, int, float], list[dict[str, Any]]] = {}
        self.graph = self._build_graph() if StateGraph else None

    def _build_graph(self):
        graph = StateGraph(GraphState)
        for name, fn in (("question", self._question), ("user", self._user), ("spec", self._spec),
                         ("raw", self._raw), ("apply", self._apply), ("e2e", self._e2e)):
            graph.add_node(name, fn)
        graph.set_entry_point("question")
        graph.add_conditional_edges("question", lambda s: "spec" if s["condition"] == "none" else "user")
        graph.add_edge("user", "spec")
        graph.add_conditional_edges("spec", lambda s: "raw" if s["pipeline"] == "spec" else "e2e")
        graph.add_edge("raw", "apply")
        graph.add_edge("apply", END)
        graph.add_edge("e2e", END)
        return graph.compile()

    def run(self, task: Task, papers: list[Paper], condition: str = "rule", seed: int = 0,
            with_clarification: bool | None = None, pipeline: str = "spec", temperature: float = 0.0) -> AgentResult:
        if with_clarification is not None:
            condition = "rule" if with_clarification else "none"
        if condition not in CONDITIONS or pipeline not in PIPELINES:
            raise ValueError("unknown condition or pipeline")
        state: GraphState = {"task": task, "papers": papers, "condition": condition, "pipeline": pipeline,
                             "seed": seed, "temperature": temperature, "questions": [], "user_answers": [],
                             "question_classifications": [], "inferred_spec": {}, "raw_extraction": [], "extraction": []}
        if self.graph:
            state = self.graph.invoke(state)
        else:
            state = self._question(state)
            if condition != "none":
                state = self._user(state)
            state = self._spec(state)
            state = self._apply(self._raw(state)) if pipeline == "spec" else self._e2e(state)
        return AgentResult(task_id=task.task_id, condition=condition, seed=seed, questions=state["questions"],
                           user_answers=state["user_answers"], question_classifications=state["question_classifications"],
                           inferred_spec=state["inferred_spec"], raw_extraction=state["raw_extraction"],
                           extraction=state["extraction"], backend=self.backend, pipeline=pipeline, temperature=temperature)

    def _chat(self, state: GraphState, system: str, user: str) -> dict[str, Any]:
        return self.client.chat_json(system, user, seed=state["seed"], temperature=state["temperature"])

    def _question(self, state: GraphState) -> GraphState:
        condition = state["condition"]
        if condition == "none":
            return state
        if condition == "rule" or self.backend == "offline":
            questions = self._rule_questions(state["task"].request)
            state["questions"] = questions[:2] if condition == "plain" else questions
            return state
        system = ("Ask up to three short clarification questions if anything is unclear. " if condition == "plain" else
                  "Identify missing experiment, output unit, polymer/site filter, and missing-value policy. Ask up to three questions about missing requirements. ")
        system += 'Return JSON {"questions": [string]}; return [] if nothing important is missing.'
        titles = ", ".join(p.title for p in state["papers"])
        response = self._chat(state, system, f"Request: {state['task'].request}\nPaper titles only: {titles}")
        state["questions"] = [str(q) for q in response.get("questions", []) if isinstance(q, str)][:3]
        return state

    @staticmethod
    def _rule_questions(request: str) -> list[str]:
        lower = request.lower()
        questions = []
        if not any(x in lower for x in ("recovery", "digestion", "aged", "aging")):
            questions.append("Which experiment or condition should I use?")
        if not re.search(r"\b(?:µm|μm|um|nm|mm|micromet(?:er|re)s?|nanomet(?:er|re)s?|millimet(?:er|re)s?)\b", lower):
            questions.append("Which unit should I use for particle size?")
        if not any(re.search(rf"\b{x}\b", request, re.I) for x in POLYMERS) and "all polymers" not in lower:
            questions.append("Which polymer should I include?")
        if not any(x in lower for x in SITES) and "all sites" not in lower:
            questions.append("Which sampling site should I include?")
        if not any(x in lower for x in ("missing", "null", "omit", "exclude", "drop")):
            questions.append("Should I omit rows with missing values or include null rows?")
        return questions[:3]

    def _classify(self, state: GraphState, question: str) -> str:
        if self.backend == "offline":
            from .metrics import question_mentions_requirement
            for key in SPEC_KEYS:
                if question_mentions_requirement(question, key):
                    return key
            return "none"
        response = self._chat(
            state,
            "Classify what requirement the question explicitly asks the user to CHOOSE or SPECIFY. "
            "Return JSON with exactly one key: {\"requirement_key\": string}. "
            "Allowed values: experiment, output_unit, polymer_filter, sampling_site_filter, "
            "missing_value_policy, none. Choose a requirement only if the question asks which "
            "experiment/condition to use, which output size unit to report, which polymers to "
            "include, which sampling sites to include, or how to handle absent measurements. "
            "Mentions of a polymer, condition, site, unit, or missing data do not suffice. "
            "Questions about output format, paper content, methods, study design, or whether "
            "measurements exist are none. If uncertain, return none. Examples:\n"
            "Which experiment or condition should I use? -> experiment\n"
            "What unit should particle sizes be reported in? -> output_unit\n"
            "Should I include all polymers or only PE? -> polymer_filter\n"
            "Which sampling sites should I include? -> sampling_site_filter\n"
            "Should missing measurements be omitted or kept as null? -> missing_value_policy\n"
            "What output format (tables, graphs)? -> none\n"
            "Are these polymers compared in the same run? -> none\n"
            "Are there specific data missing from the papers? -> none\n"
            "What methods did these studies use? -> none\n"
            "What sizes did the papers report? -> none",
            question,
        )
        key = response.get("requirement_key", "none")
        return key if key in SPEC_KEYS else "none"

    @staticmethod
    def answer_for_key(key: str, hidden: dict[str, Any]) -> str:
        if key == "none":
            return "No preference."
        value = hidden[key]
        if key == "experiment":
            return f"Use {value}."
        if key == "output_unit":
            return f"Report particle sizes in {value}."
        if key == "polymer_filter":
            return f"Include only {value}." if value else "Include all polymers; no polymer filter."
        if key == "sampling_site_filter":
            return f"Include only {value}." if value else "Include all sampling sites; no site filter."
        return f"Use the missing-value policy: {value}."

    def _user(self, state: GraphState) -> GraphState:
        from .metrics import question_mentions_requirement

        classifications = []
        for question in state["questions"]:
            model_key = self._classify(state, question)
            key = model_key if question_mentions_requirement(question, model_key) else "none"
            answer = self.answer_for_key(key, state["task"].hidden)
            classifications.append({"question": question, "model_requirement_key": model_key,
                                    "requirement_key": key, "answer": answer})
        state["question_classifications"] = classifications
        state["user_answers"] = [item["answer"] for item in classifications]
        return state

    def _spec(self, state: GraphState) -> GraphState:
        transcript = "\n".join(f"Q: {q}\nA: {a}" for q, a in zip(state["questions"], state["user_answers"]))
        if self.backend == "offline":
            state["inferred_spec"] = self._offline_spec(state["task"].request + "\n" + transcript)
        else:
            system = ('Infer requirements from the request and clarification transcript. No paper text is available. '
                      'Return JSON with exactly five keys: experiment, output_unit, polymer_filter, sampling_site_filter, '
                      'missing_value_policy. Experiment must be "digestion/recovery" or "accelerated aging"; '
                      'default to "digestion/recovery" if unstated. Output unit must be "nm", "µm", or "mm"; '
                      'default to "µm" if unstated. Polymer filter must be PE, PP, PS, PET, PVC, PA, or null; '
                      'site filter must be river, lake, coastal sand, wastewater, soil, or null. Use null for no filter. '
                      'Missing-value policy must be "omit row" or "include row with null"; default to "omit row" if unstated. '
                      'Do not infer filters from paper titles.')
            response = self._chat(state, system, f"Request: {state['task'].request}\nClarification transcript:\n{transcript}")
            state["inferred_spec"] = {key: response.get(key) for key in SPEC_KEYS}
        return state

    @staticmethod
    def _offline_spec(text: str) -> dict[str, Any]:
        from .metrics import normalize_polymer, normalize_unit
        lower = text.lower()
        experiment = "accelerated aging" if any(x in lower for x in ("aging", "aged")) else "digestion/recovery"
        unit_match = re.search(r"\b(?:nm|µm|μm|um|mm|nanomet(?:er|re)s?|micromet(?:er|re)s?|millimet(?:er|re)s?)\b", lower)
        unit = normalize_unit(unit_match.group(0)) if unit_match else "µm"
        polymer = next((normalize_polymer(m.group(0)) for m in re.finditer(r"\b(?:PE|PP|PS|PET|PVC|PA)\b", text, re.I)), None)
        site = next((s for s in SITES if s in lower), None)
        missing = "include row with null" if any(x in lower for x in ("include a null", "include null", "keep a place", "including missing", "do not drop")) else "omit row"
        return dict(experiment=experiment, output_unit=unit, polymer_filter=polymer,
                    sampling_site_filter=site, missing_value_policy=missing)

    def _raw(self, state: GraphState) -> GraphState:
        cache_key = (state["task"].task_id, state["seed"], state["temperature"])
        if cache_key in self.raw_cache:
            state["raw_extraction"] = self.raw_cache[cache_key]
            return state
        if self.backend == "offline":
            state["raw_extraction"] = [dict(paper_id=p.paper_id, polymer_type=p.polymer_type,
                                            particle_size=m.particle_size, unit=m.unit,
                                            experiment=m.experiment, sampling_site=p.sampling_site)
                                       for p in state["papers"] for m in p.measurements]
            self.raw_cache[cache_key] = state["raw_extraction"]
            return state
        papers = "\n".join(f"{p.paper_id} — {p.title}: {p.text}" for p in state["papers"])
        system = ('Extract every experiment particle-size measurement from the papers. Keep numeric values and units as written; '
                  'include null for unreported experiment sizes. Do not apply filters, conversions, or missing-value policy. '
                  'Use canonical experiment labels exactly "digestion/recovery" and "accelerated aging" for the two arms. '
                  'Use canonical site labels river, lake, coastal sand, wastewater, or soil. '
                  'Use polymer codes PE, PP, PS, PET, PVC, or PA. Do not confuse filter pore sizes or exposure settings with particle sizes. '
                  'Return JSON {"rows": [{"paper_id": string, "polymer_type": string, "particle_size": number|null, '
                  '"unit": string|null, "experiment": string, "sampling_site": string}]}.' )
        response = self._chat(state, system, f"Request: {state['task'].request}\nPapers:\n{papers}")
        state["raw_extraction"] = response.get("rows", []) if isinstance(response.get("rows"), list) else []
        self.raw_cache[cache_key] = state["raw_extraction"]
        return state

    def _apply(self, state: GraphState) -> GraphState:
        state["extraction"] = apply_spec(state["raw_extraction"], state["inferred_spec"])
        return state

    def _e2e(self, state: GraphState) -> GraphState:
        if self.backend == "offline":
            state = self._raw(state)
            return self._apply(state)
        papers = "\n".join(f"{p.paper_id} — {p.title}: {p.text}" for p in state["papers"])
        transcript = "\n".join(f"Q: {q}\nA: {a}" for q, a in zip(state["questions"], state["user_answers"]))
        system = ('Extract scientific data directly using the request, clarification, and paper text. Return JSON '
                  '{"rows": [{"paper_id": string, "polymer_type": string, "particle_size": number|null, '
                  '"unit": string, "experiment": string, "sampling_site": string}]}.' )
        response = self._chat(state, system, f"Request: {state['task'].request}\nClarification transcript:\n{transcript}\nPapers:\n{papers}")
        state["extraction"] = response.get("rows", []) if isinstance(response.get("rows"), list) else []
        return state
