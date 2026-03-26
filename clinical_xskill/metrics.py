from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from evaluators.pathology_evaluator import best_effort_cover_fast
from evaluate_cdm import load_evaluator


TOOL_ORDER = ["Physical Examination", "Laboratory Tests", "Imaging"]


def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    precision = inter / len(a)
    recall = inter / len(b)
    return 2 * precision * recall / (precision + recall)


def _extract_agent_actions(intermediate_steps: Sequence[Tuple[Any, str]]) -> List[str]:
    actions: List[str] = []
    for action, _ in intermediate_steps:
        tool = getattr(action, "tool", "")
        if tool in TOOL_ORDER:
            actions.append(tool)
    return actions


def _extract_agent_lab_set(intermediate_steps: Sequence[Tuple[Any, str]]) -> set:
    lab_ids: List[int] = []
    for action, _ in intermediate_steps:
        if getattr(action, "tool", "") != "Laboratory Tests":
            continue
        tool_input = getattr(action, "tool_input", {})
        if isinstance(tool_input, dict):
            for item in tool_input.get("action_input", []):
                try:
                    lab_ids.append(int(item))
                except (TypeError, ValueError):
                    continue
    labels, uncovered = best_effort_cover_fast(lab_ids)
    return set(labels + [str(v) for v in uncovered])


def _extract_source_lab_set(source: Dict[str, Any]) -> set:
    labels, uncovered = best_effort_cover_fast(list(source.get("Laboratory Tests", {}).keys()))
    return set(labels + [str(v) for v in uncovered])


def _extract_agent_imaging_set(intermediate_steps: Sequence[Tuple[Any, str]]) -> set:
    items = set()
    for action, _ in intermediate_steps:
        if getattr(action, "tool", "") != "Imaging":
            continue
        tool_input = getattr(action, "tool_input", {})
        if not isinstance(tool_input, dict):
            continue
        action_input = tool_input.get("action_input", {})
        if not isinstance(action_input, dict):
            continue
        region = action_input.get("region")
        modality = action_input.get("modality")
        if region and modality:
            items.add((region, modality))
    return items


def _extract_source_imaging_set(source: Dict[str, Any]) -> set:
    items = set()
    for imaging in source.get("Radiology", []) or []:
        region = imaging.get("Region")
        modality = imaging.get("Modality")
        if region and modality:
            items.add((region, modality))
    return items


def _order_concordance(agent_actions: List[str]) -> float:
    shared = [tool for tool in TOOL_ORDER if tool in agent_actions]
    if len(shared) < 2:
        return 1.0
    first_positions = {tool: agent_actions.index(tool) for tool in shared}
    pairs = 0
    consistent = 0
    for i in range(len(shared)):
        for j in range(i + 1, len(shared)):
            pairs += 1
            if first_positions[shared[i]] < first_positions[shared[j]]:
                consistent += 1
    if pairs == 0:
        return 1.0
    return consistent / pairs


def _guideline_scores(pathology: str, scores: Dict[str, Any]) -> Dict[str, float]:
    evaluator = load_evaluator(pathology)
    pe_score = 100.0 if scores.get("Physical Examination", 0) else (
        50.0 if scores.get("Late Physical Examination", 0) else 0.0
    )
    lab_max = max(len(getattr(evaluator, "required_lab_tests", {})), 1)
    lab_score = 100.0 * float(scores.get("Laboratory Tests", 0)) / float(lab_max)
    imaging_raw = float(scores.get("Imaging", 0))
    imaging_score = 100.0 if imaging_raw >= 2 else (50.0 if imaging_raw >= 1 else 0.0)
    return {
        "PE Timing Score": pe_score,
        "Lab Adherence Score": lab_score,
        "Imaging Adherence Score": imaging_score,
        "Guideline Adherence Score": (pe_score + lab_score + imaging_score) / 3.0,
    }


def _experience_adoption_rate(result: Dict[str, Any]) -> float:
    memory = result.get("clinical_xskill", {}) or {}
    retrieval_events = memory.get("retrieval_events", []) or []
    if not retrieval_events:
        return 0.0
    actions = _extract_agent_actions(result.get("intermediate_steps", []))
    adopted = 0
    for event in retrieval_events:
        round_index = int(event.get("round_index", 0))
        future_actions = actions[round_index : round_index + 2]
        recommended = set(event.get("recommended_action_types", []) or [])
        if recommended and any(action in recommended for action in future_actions):
            adopted += 1
    return adopted / len(retrieval_events)


def _skill_workflow_alignment(result: Dict[str, Any]) -> float:
    memory = result.get("clinical_xskill", {}) or {}
    retrieval_events = memory.get("retrieval_events", []) or []
    if not retrieval_events:
        return 0.0
    actions = _extract_agent_actions(result.get("intermediate_steps", []))
    scores: List[float] = []
    for event in retrieval_events:
        workflow = [tool for tool in event.get("skill_action_types", []) or [] if tool in TOOL_ORDER]
        if not workflow:
            continue
        future_actions = actions[event.get("round_index", 0) :]
        shared = [tool for tool in workflow if tool in future_actions]
        if len(shared) < 2:
            scores.append(1.0 if shared else 0.0)
            continue
        pos = {tool: future_actions.index(tool) for tool in shared}
        pairs = 0
        ok = 0
        for i in range(len(shared)):
            for j in range(i + 1, len(shared)):
                pairs += 1
                if pos[shared[i]] < pos[shared[j]]:
                    ok += 1
        scores.append(ok / pairs if pairs else 1.0)
    return _mean(scores)


def compute_case_metrics(
    result: Dict[str, Any],
    source: Dict[str, Any],
    pathology: str,
) -> Dict[str, float]:
    scores = result.get("scores", {}) or {}
    answers = result.get("answers", {}) or {}
    intermediate_steps = result.get("intermediate_steps", []) or []

    agent_actions = _extract_agent_actions(intermediate_steps)
    case_metrics = {
        "Strict Diagnosis Accuracy": float(scores.get("Diagnosis", 0)),
        "Gracious Diagnosis Accuracy": float(scores.get("Gracious Diagnosis", 0)),
        "PE Agreement": 1.0 if "Physical Examination" in agent_actions else 0.0,
        "Laboratory-set F1": _f1(
            _extract_agent_lab_set(intermediate_steps),
            _extract_source_lab_set(source),
        ),
        "Imaging-set F1": _f1(
            _extract_agent_imaging_set(intermediate_steps),
            _extract_source_imaging_set(source),
        ),
        "Action-order Concordance": _order_concordance(agent_actions),
        "Rounds": float(scores.get("Rounds", 0)),
        "Invalid Tools": float(scores.get("Invalid Tools", 0)),
        "Unnecessary Laboratory Tests": float(
            len(answers.get("Unnecessary Laboratory Tests", []) or [])
        ),
        "Unnecessary Imaging": float(
            len(answers.get("Unnecessary Imaging", []) or [])
        ),
        "Action Parsing": float(scores.get("Action Parsing", 0)),
        "Diagnosis Parsing": float(scores.get("Diagnosis Parsing", 0)),
        "Treatment Parsing": float(scores.get("Treatment Parsing", 0)),
        "Experience Adoption Rate": _experience_adoption_rate(result),
        "Skill Workflow Alignment": _skill_workflow_alignment(result),
    }
    case_metrics.update(_guideline_scores(pathology, scores))
    return case_metrics


def aggregate_metrics(
    experiment_results: Dict[str, Dict[Any, Dict[str, Any]]],
    source_by_id: Dict[Any, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[Any, Dict[str, float]]]]:
    overall_rows: List[Dict[str, Any]] = []
    by_pathology_rows: List[Dict[str, Any]] = []
    case_metrics_by_experiment: Dict[str, Dict[Any, Dict[str, float]]] = {}

    for experiment, results in experiment_results.items():
        per_case: Dict[Any, Dict[str, float]] = {}
        grouped: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        for case_id, result in results.items():
            source = source_by_id[case_id]
            pathology = source["pathology"]
            metrics = compute_case_metrics(result=result, source=source, pathology=pathology)
            per_case[case_id] = metrics
            grouped[pathology].append(metrics)
        case_metrics_by_experiment[experiment] = per_case

        if per_case:
            overall = {"Experiment": experiment, "Num Cases": len(per_case)}
            for key in next(iter(per_case.values())).keys():
                overall[key] = _mean([item[key] for item in per_case.values()])
            overall_rows.append(overall)

        for pathology, items in grouped.items():
            row = {"Experiment": experiment, "Pathology": pathology, "Num Cases": len(items)}
            for key in items[0].keys():
                row[key] = _mean([item[key] for item in items])
            by_pathology_rows.append(row)

    overall_df = pd.DataFrame(overall_rows)
    by_pathology_df = pd.DataFrame(by_pathology_rows)
    return overall_df, by_pathology_df, case_metrics_by_experiment


def compute_improvement_case_rate(
    baseline_results: Dict[Any, Dict[str, Any]],
    candidate_results: Dict[Any, Dict[str, Any]],
) -> float:
    shared_ids = [case_id for case_id in candidate_results if case_id in baseline_results]
    if not shared_ids:
        return 0.0
    improvements = 0
    for case_id in shared_ids:
        base_score = float((baseline_results[case_id].get("scores", {}) or {}).get("Diagnosis", 0))
        cand_score = float((candidate_results[case_id].get("scores", {}) or {}).get("Diagnosis", 0))
        if cand_score > base_score:
            improvements += 1
    return improvements / len(shared_ids)
