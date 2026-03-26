from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

from evaluators.pathology_evaluator import best_effort_cover_fast


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _canonical_lab_labels(item_ids: List[Any]) -> List[str]:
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


def select_best_rollout(rollouts: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], int]:
    def _score(item: Dict[str, Any]) -> Tuple[float, float, float]:
        scores = item.get("scores", {})
        strict_acc = float(scores.get("Diagnosis", 0))
        gracious_acc = float(scores.get("Gracious Diagnosis", 0))
        pe = float(scores.get("Physical Examination", 0))
        late_pe = float(scores.get("Late Physical Examination", 0))
        lab = float(scores.get("Laboratory Tests", 0))
        imaging = float(scores.get("Imaging", 0))
        invalid_tools = float(scores.get("Invalid Tools", 0))
        rounds = float(scores.get("Rounds", 0))
        composite = (
            5.0 * strict_acc
            + 4.0 * gracious_acc
            + 1.2 * pe
            + 0.6 * late_pe
            + 0.8 * lab
            + 0.8 * imaging
            - 0.6 * invalid_tools
            - 0.08 * rounds
        )
        return composite, strict_acc, gracious_acc

    best_index = 0
    best_item = rollouts[0]
    best_score = _score(best_item)
    for index, rollout in enumerate(rollouts[1:], start=1):
        current_score = _score(rollout)
        if current_score > best_score:
            best_index = index
            best_item = rollout
            best_score = current_score
    return best_item, best_index


def need_additional_rollouts(result: Dict[str, Any], max_rounds: int = 8) -> bool:
    scores = result.get("scores", {})
    if not scores.get("Diagnosis", 0) and not scores.get("Gracious Diagnosis", 0):
        return True
    if scores.get("Invalid Tools", 0) > 0:
        return True
    if scores.get("Late Physical Examination", 0) == 0:
        return True
    if scores.get("Imaging", 0) == 0:
        return True
    if scores.get("Rounds", 0) > max_rounds:
        return True
    return False


def build_rollout_temperatures(max_rollouts: int) -> List[float]:
    temps = [0.1]
    for temp in (0.35, 0.55):
        if len(temps) >= max_rollouts:
            break
        temps.append(temp)
    return temps


def _extract_recommended_actions(best_rollout: Dict[str, Any]) -> List[Dict[str, Any]]:
    actions: List[Dict[str, Any]] = []
    seen = set()
    for action, _ in best_rollout.get("intermediate_steps", []):
        tool = getattr(action, "tool", "")
        tool_input = getattr(action, "tool_input", {})
        if tool == "Physical Examination" and tool not in seen:
            actions.append({"tool": tool})
            seen.add(tool)
        elif tool == "Laboratory Tests":
            labels = []
            if isinstance(tool_input, dict):
                labels = _canonical_lab_labels(tool_input.get("action_input", []))
            if labels:
                actions.append({"tool": tool, "items": labels[:8]})
            elif tool not in seen:
                actions.append({"tool": tool})
            seen.add(tool)
        elif tool == "Imaging":
            payload = {"tool": tool}
            if isinstance(tool_input, dict):
                action_input = tool_input.get("action_input", {})
                if isinstance(action_input, dict):
                    payload["region"] = action_input.get("region")
                    payload["modality"] = action_input.get("modality")
            actions.append(payload)
            seen.add(tool)
    return actions


def build_experience_entry(
    case_id: Any,
    pathology: str,
    patient_history: str,
    best_rollout: Dict[str, Any],
    all_rollouts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    output = _safe_text(best_rollout.get("output", ""))
    scores = best_rollout.get("scores", {})
    message = _safe_text(best_rollout.get("message", ""))
    strict_ok = bool(scores.get("Diagnosis", 0))
    gracious_ok = bool(scores.get("Gracious Diagnosis", 0))
    correctness = "correct" if strict_ok or gracious_ok else "incorrect"

    trigger = _safe_text(patient_history)[:600]
    recommended_actions = _extract_recommended_actions(best_rollout)

    pitfall = ""
    for rollout in all_rollouts:
        if rollout is best_rollout:
            continue
        alt_scores = rollout.get("scores", {})
        if alt_scores.get("Diagnosis", 0) < scores.get("Diagnosis", 0):
            pitfall = _safe_text(rollout.get("message", "")) or message
            break

    diagnostic_rule = (
        f"Favor {pathology} when the evolving evidence matches the observed pattern and "
        "complete the core workup before committing to the diagnosis."
    )
    if message:
        diagnostic_rule = message

    return {
        "case_id": str(case_id),
        "pathology": pathology,
        "correctness": correctness,
        "trigger": trigger,
        "recommended_actions": recommended_actions,
        "diagnostic_rule": diagnostic_rule,
        "pitfall": pitfall,
        "final_output": output,
    }


def build_skill_fragment(
    case_id: Any,
    pathology: str,
    best_rollout: Dict[str, Any],
) -> Dict[str, Any]:
    scores = best_rollout.get("scores", {})
    actions = _extract_recommended_actions(best_rollout)
    action_bits: List[str] = []
    for action in actions:
        tool = action.get("tool")
        if tool == "Laboratory Tests" and action.get("items"):
            action_bits.append(f"obtain {', '.join(action['items'][:5])}")
        elif tool == "Imaging":
            region = action.get("region")
            modality = action.get("modality")
            if region and modality:
                action_bits.append(f"use {region} {modality}")
            else:
                action_bits.append("use targeted imaging")
        elif tool:
            action_bits.append(tool.lower())
    if not action_bits:
        action_bits = ["stabilize the workup with physical examination, labs, and imaging"]

    content = (
        f"For suspected {pathology}, prefer a compact workflow: "
        + "; ".join(action_bits)
        + ". "
    )
    if scores.get("Imaging", 0) == 0:
        content += "Do not skip pathology-appropriate abdominal imaging. "
    if scores.get("Late Physical Examination", 0) == 0:
        content += "Perform physical examination early in the encounter. "
    feedback = _safe_text(best_rollout.get("message", ""))
    if feedback:
        content += feedback
    return {
        "case_id": str(case_id),
        "pathology": pathology,
        "content": content.strip(),
    }


def update_knowledge_from_rollouts(
    controller: Any,
    case_id: Any,
    pathology: str,
    patient_history: str,
    rollouts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    best_rollout, best_index = select_best_rollout(rollouts)
    critique = {
        "case_id": str(case_id),
        "pathology": pathology,
        "num_rollouts": len(rollouts),
        "selected_rollout_index": best_index,
        "rollout_scores": [item.get("scores", {}) for item in rollouts],
    }

    exp_entry = build_experience_entry(
        case_id=case_id,
        pathology=pathology,
        patient_history=patient_history,
        best_rollout=best_rollout,
        all_rollouts=rollouts,
    )
    skill_fragment = build_skill_fragment(
        case_id=case_id,
        pathology=pathology,
        best_rollout=best_rollout,
    )

    if controller.config.use_experience:
        controller.experience_bank.add_entries([exp_entry])
        critique["experience_id"] = exp_entry.get("experience_id")
    if controller.config.use_skill:
        controller.skill_library.add_fragment(skill_fragment)
        critique["skill_id"] = skill_fragment.get("skill_id")

    critique_dir = os.path.join(controller.persist_dir, "critiques")
    os.makedirs(critique_dir, exist_ok=True)
    with open(
        os.path.join(critique_dir, f"{case_id}.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(critique, f, ensure_ascii=False, indent=2)
    controller.save()
    return critique
