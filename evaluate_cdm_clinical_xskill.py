import argparse
import glob
import json
import os
from os.path import join
from typing import Any, Dict

import pandas as pd

from clinical_xskill.metrics import aggregate_metrics, compute_improvement_case_rate
from dataset.utils import load_hadm_from_file
from utils.logging import read_from_pickle_file


PATHOLOGIES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]


def _first_non_empty(values):
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _first_existing_path(candidates):
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def _default_base_mimic_eval() -> str:
    return _first_non_empty(
        [
            os.getenv("DXEVOLVE_BASE_MIMIC_EVAL"),
            _first_existing_path([
                "/root/autodl-tmp/data/mimic-iv-ext/",
                "../MIMIC-Clinical-Decision-Making-Dataset",
            ]),
            "/root/autodl-tmp/data/mimic-iv-ext/",
        ]
    )


def _default_lab_test_mapping_path() -> str:
    return _first_non_empty(
        [
            os.getenv("DXEVOLVE_LAB_TEST_MAPPING_PATH"),
            _first_existing_path([
                "/root/autodl-tmp/data/mimic-iv-ext/lab_test_mapping.pkl",
                "../MIMIC-Clinical-Decision-Making-Dataset/lab_test_mapping.pkl",
            ]),
            "/root/autodl-tmp/data/mimic-iv-ext/lab_test_mapping.pkl",
        ]
    )


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _safe_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def _find_latest_suite(suite_root: str) -> str:
    candidates = [path for path in glob.glob(join(suite_root, "*")) if os.path.isdir(path)]
    if not candidates:
        raise FileNotFoundError(f"No suite directory found under {suite_root}")
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def _load_manifest(suite_dir: str) -> Dict[str, Any]:
    manifest_path = join(suite_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_sources(base_mimic_eval: str) -> Dict[Any, Dict[str, Any]]:
    sources = {}
    for pathology in PATHOLOGIES:
        payload = load_hadm_from_file(
            f"{pathology}_hadm_info_clean",
            base_mimic=base_mimic_eval,
        )
        for case_id, item in payload.items():
            item["pathology"] = pathology
        sources.update(payload)
    return sources


def _load_results(results_path: str) -> Dict[Any, Dict[str, Any]]:
    results = {}
    for item in read_from_pickle_file(results_path):
        if isinstance(item, dict):
            results.update(item)
    return results


def _filter_eval_cases(results: Dict[Any, Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    return {
        case_id: item
        for case_id, item in results.items()
        if item.get("phase") == "evaluation"
    }


def run_evaluation(args):
    os.environ["DXEVOLVE_LAB_TEST_MAPPING_PATH"] = args.lab_test_mapping_path
    suite_dir = args.suite_dir or _find_latest_suite(args.suite_root)
    manifest = _load_manifest(suite_dir)
    sources = _load_sources(args.base_mimic_eval)
    experiment_results = {}
    selected_experiments = set(args.experiments or [])

    for exp_key, meta in manifest.get("experiments", {}).items():
        if selected_experiments and exp_key not in selected_experiments:
            continue
        results_path = meta.get("results_path")
        if not results_path or not os.path.isfile(results_path):
            continue
        experiment_results[exp_key] = _filter_eval_cases(_load_results(results_path))

    overall_df, by_pathology_df, case_metrics = aggregate_metrics(
        experiment_results=experiment_results,
        source_by_id=sources,
    )

    if "dxevolve" in experiment_results and not overall_df.empty:
        overall_df["Improvement Case Rate vs DxEvolve"] = overall_df["Experiment"].apply(
            lambda name: compute_improvement_case_rate(
                baseline_results=experiment_results["dxevolve"],
                candidate_results=experiment_results.get(name, {}),
            )
            if name != "dxevolve"
            else 0.0
        )

    if args.omit_dcx_only_metrics:
        drop_cols = [
            "Experience Adoption Rate",
            "Skill Workflow Alignment",
            "Improvement Case Rate vs DxEvolve",
        ]
        overall_df = overall_df.drop(columns=[c for c in drop_cols if c in overall_df.columns])
        by_pathology_df = by_pathology_df.drop(columns=[c for c in drop_cols if c in by_pathology_df.columns])
        if case_metrics:
            for experiment, metrics_by_case in case_metrics.items():
                for case_id, metrics in metrics_by_case.items():
                    for key in drop_cols:
                        metrics.pop(key, None)

    output_dir = join(suite_dir, args.output_subdir)
    _ensure_dir(output_dir)

    overall_path = join(output_dir, "overall_metrics.csv")
    by_pathology_path = join(output_dir, "metrics_by_pathology.csv")
    overall_df.to_csv(overall_path, index=False)
    by_pathology_df.to_csv(by_pathology_path, index=False)

    case_rows = []
    for experiment, metrics_by_case in case_metrics.items():
        for case_id, metrics in metrics_by_case.items():
            row = {"Experiment": experiment, "Case ID": case_id}
            row.update(metrics)
            case_rows.append(row)
    pd.DataFrame(case_rows).to_csv(join(output_dir, "case_metrics.csv"), index=False)

    summary_lines = [
        f"# Clinical XSkill Evaluation Summary",
        "",
        f"Suite Dir: {suite_dir}",
        "",
        "## Overall Metrics",
        "",
        _safe_markdown(overall_df),
        "",
        "## Metrics by Pathology",
        "",
        _safe_markdown(by_pathology_df),
        "",
        "## Metric Notes",
        "",
        "- Strict Diagnosis Accuracy: exact final diagnosis accuracy.",
        "- Gracious Diagnosis Accuracy: clinically reasonable diagnosis accuracy with evaluator tolerance.",
        "- Guideline Adherence Score: average of PE timing, lab adherence, and imaging adherence.",
        "- PE Agreement: whether the agent performed physical examination in the case.",
        "- Laboratory-set F1: overlap between requested lab set and chart-derived lab set.",
        "- Imaging-set F1: overlap between requested imaging set and chart-derived imaging set.",
        "- Action-order Concordance: agreement with the broad clinician order PE -> labs -> imaging.",
    ]
    if not args.omit_dcx_only_metrics:
        summary_lines.extend([
            "- Experience Adoption Rate: how often retrieved experience recommendations are followed in the next two actions.",
            "- Skill Workflow Alignment: agreement between adapted skill workflow suggestions and later executed actions.",
            "- Improvement Case Rate vs DxEvolve: fraction of evaluation cases corrected relative to the DxEvolve baseline.",
        ])

    with open(join(output_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines).strip() + "\n")

    return {
        "suite_dir": suite_dir,
        "output_dir": output_dir,
        "overall_path": overall_path,
        "by_pathology_path": by_pathology_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser("evaluate_cdm_clinical_xskill")
    parser.add_argument("--suite_root", type=str, default="./clinical_xskill_runs")
    parser.add_argument("--suite_dir", type=str, default=None)
    parser.add_argument(
        "--base_mimic_eval",
        type=str,
        default=_default_base_mimic_eval(),
    )
    parser.add_argument(
        "--lab_test_mapping_path",
        type=str,
        default=_default_lab_test_mapping_path(),
    )
    parser.add_argument("--experiments", nargs="*", default=None)
    parser.add_argument("--output_subdir", type=str, default="evaluation")
    parser.add_argument(
        "--omit_dcx_only_metrics",
        type=lambda x: str(x).lower() != "false",
        default=False,
    )
    args = parser.parse_args()
    run_evaluation(args)
