from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from evaluators.pathology_evaluator import best_effort_cover_fast


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _truncate(text: str, limit: int = 300) -> str:
    text = _safe_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


@dataclass
class EncounterState:
    case_id: str
    round_count: int
    history_excerpt: str
    actions_done: List[str] = field(default_factory=list)
    ordered_labs: List[str] = field(default_factory=list)
    ordered_imaging: List[str] = field(default_factory=list)
    last_observations: List[str] = field(default_factory=list)
    has_physical_exam: bool = False
    has_labs: bool = False
    has_imaging: bool = False
    missing_core_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_card(self) -> str:
        lines = [
            f"Case ID: {self.case_id}",
            f"Round Count: {self.round_count}",
            f"History Excerpt: {self.history_excerpt or 'N/A'}",
            "Actions Done: " + (", ".join(self.actions_done) if self.actions_done else "None"),
            "Ordered Labs: " + (", ".join(self.ordered_labs) if self.ordered_labs else "None"),
            "Ordered Imaging: "
            + (", ".join(self.ordered_imaging) if self.ordered_imaging else "None"),
            "Missing Core Actions: "
            + (", ".join(self.missing_core_actions) if self.missing_core_actions else "None"),
        ]
        if self.last_observations:
            lines.append("Recent Findings:")
            for obs in self.last_observations:
                lines.append(f"- {obs}")
        return "\n".join(lines)


class EncounterStateBuilder:
    def __init__(self, lab_test_mapping_df: pd.DataFrame):
        self.lab_test_mapping_df = lab_test_mapping_df

    def _canonical_lab_labels(self, item_ids: List[Any]) -> List[str]:
        valid_ids: List[int] = []
        for item in item_ids or []:
            try:
                valid_ids.append(int(item))
            except (TypeError, ValueError):
                continue
        labels, uncovered = best_effort_cover_fast(valid_ids)
        if uncovered:
            labels.extend([str(v) for v in uncovered])
        return list(dict.fromkeys(labels))

    def _format_imaging(self, action_input: Any) -> str:
        if not isinstance(action_input, dict):
            return _safe_text(action_input)
        region = _safe_text(action_input.get("region"))
        modality = _safe_text(action_input.get("modality"))
        if region and modality:
            return f"{region} {modality}"
        return _safe_text(action_input.get("action_input"))

    def build(
        self,
        case_id: str,
        patient_history: str,
        intermediate_steps: Sequence[Tuple[Any, str]],
    ) -> EncounterState:
        actions_done: List[str] = []
        ordered_labs: List[str] = []
        ordered_imaging: List[str] = []
        last_observations: List[str] = []

        has_physical_exam = False
        has_labs = False
        has_imaging = False

        for action, observation in intermediate_steps:
            tool = getattr(action, "tool", "")
            if not tool:
                continue

            actions_done.append(tool)

            tool_input = getattr(action, "tool_input", {})
            if tool == "Physical Examination":
                has_physical_exam = True
            elif tool == "Laboratory Tests":
                has_labs = True
                if isinstance(tool_input, dict):
                    ordered_labs.extend(
                        self._canonical_lab_labels(tool_input.get("action_input", []))
                    )
            elif tool == "Imaging":
                has_imaging = True
                if isinstance(tool_input, dict):
                    ordered_imaging.append(self._format_imaging(tool_input.get("action_input", {})))

            obs_text = _truncate(observation, 240)
            if obs_text:
                last_observations.append(f"{tool}: {obs_text}")

        missing_core_actions: List[str] = []
        if not has_physical_exam:
            missing_core_actions.append("Physical Examination")
        if not has_labs:
            missing_core_actions.append("Laboratory Tests")
        if not has_imaging:
            missing_core_actions.append("Imaging")

        return EncounterState(
            case_id=str(case_id),
            round_count=len(intermediate_steps),
            history_excerpt=_truncate(patient_history, 800),
            actions_done=actions_done,
            ordered_labs=list(dict.fromkeys(ordered_labs)),
            ordered_imaging=list(dict.fromkeys(ordered_imaging)),
            last_observations=last_observations[-4:],
            has_physical_exam=has_physical_exam,
            has_labs=has_labs,
            has_imaging=has_imaging,
            missing_core_actions=missing_core_actions,
        )
