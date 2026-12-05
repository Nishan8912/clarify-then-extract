from __future__ import annotations

from .models import Measurement, Paper, Task


_PAPER_SPECS = [
    ("MP-001", "River sediment survey", "PE", 120, 850),
    ("MP-002", "Wastewater treatment comparison", "PP", 75, 640),
    ("MP-003", "Coastal sand spectroscopy", "PS", 210, 1200),
    ("MP-004", "Lake water filtration study", "PET", 90, 500),
    ("MP-005", "Stormwater runoff analysis", "PVC", 160, 980),
    ("MP-006", "Agricultural soil amendment study", "PA", 45, 310),
    ("MP-007", "Sea-surface microlitter survey", "PE", 300, 1500),
    ("MP-008", "Drinking-water exposure study", "PP", 60, 430),
    ("MP-009", "Estuary transport experiment", "PS", 180, 1100),
    ("MP-010", "Urban dust characterization", "PET", 130, 760),
]


def make_papers() -> list[Paper]:
    papers: list[Paper] = []
    for paper_id, title, polymer, recovery_size, aging_size in _PAPER_SPECS:
        measurements = (
            Measurement("digestion/recovery", polymer, recovery_size, "µm"),
            Measurement("accelerated aging", polymer, aging_size, "nm"),
        )
        text = (
            f"{paper_id}: {title}. Fourier-transform infrared spectroscopy identified "
            f"polymer {polymer}. In the digestion/recovery experiment, the reported "
            f"particle size was {recovery_size} µm. In a separate accelerated aging "
            f"experiment, the reported particle size was {aging_size} nm."
        )
        papers.append(Paper(paper_id, title, text, measurements))
    return papers


def make_tasks() -> list[Task]:
    paper_ids = tuple(item[0] for item in _PAPER_SPECS)
    tasks: list[Task] = []
    for index, experiment in enumerate(("digestion/recovery", "accelerated aging"), start=1):
        unit = "µm" if experiment == "digestion/recovery" else "nm"
        phrase = "" if experiment == "digestion/recovery" else " after accelerated aging"
        for paper_index in range(10):
            task_number = index * 10 + paper_index - 9
            tasks.append(
                Task(
                    task_id=f"T{task_number:02d}",
                    request=(
                        "Extract polymer type and particle size from these ten microplastics "
                        f"papers{phrase}. Return one row per paper."
                    ),
                    paper_ids=paper_ids,
                    hidden_experiment=experiment,
                    hidden_unit=unit,
                )
            )
    return tasks


def task_by_id(task_id: str) -> Task:
    for task in make_tasks():
        if task.task_id == task_id:
            return task
    raise KeyError(f"Unknown task: {task_id}")

