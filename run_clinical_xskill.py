import argparse
import json
import os
import pickle
import random
import time
from copy import deepcopy
from datetime import datetime
from os.path import join
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from loguru import logger

from agents.agent import build_agent_executor_ZeroShot
from clinical_xskill.accumulation import (
    build_rollout_temperatures,
    need_additional_rollouts,
    update_knowledge_from_rollouts,
)
from clinical_xskill.memory import ClinicalMemoryController, MemoryConfig
from clinical_xskill.state import EncounterStateBuilder
from dataset.utils import load_hadm_from_file
from evaluate_cdm import get_feedback
from models.models import CustomLLM
from run import apply_model_cfg_to_args, build_parser, load_model_cfg
from tools.retrieve import ExperienceStore
from utils.logging import append_to_pickle_file, read_from_pickle_file

MODEL_CFG_DIR = "./configs/model"


EXPERIMENT_SPECS = [
    {
        "key": "dxevolve_wo_dcp",
        "label": "DxEvolve w/o DCP",
        "mode": "baseline",
        "use_exp": False,
    },
    {
        "key": "dxevolve",
        "label": "DxEvolve",
        "mode": "baseline",
        "use_exp": True,
    },
    {
        "key": "dcx_wo_skill",
        "label": "DCX w/o skill",
        "mode": "dcx",
        "memory": MemoryConfig(
            use_skill=False,
            use_experience=True,
            use_task_decomposition=True,
            use_dynamic_state_refresh=True,
        ),
    },
    {
        "key": "dcx_wo_experience",
        "label": "DCX w/o experience",
        "mode": "dcx",
        "memory": MemoryConfig(
            use_skill=True,
            use_experience=False,
            use_task_decomposition=True,
            use_dynamic_state_refresh=True,
        ),
    },
    {
        "key": "dcx_wo_task_decomposition",
        "label": "DCX w/o Task Decomposition",
        "mode": "dcx",
        "memory": MemoryConfig(
            use_skill=True,
            use_experience=True,
            use_task_decomposition=False,
            use_dynamic_state_refresh=True,
        ),
    },
    {
        "key": "dcx_wo_dynamic_state_refresh",
        "label": "DCX w/o Dynamic State Refresh",
        "mode": "dcx",
        "memory": MemoryConfig(
            use_skill=True,
            use_experience=True,
            use_task_decomposition=True,
            use_dynamic_state_refresh=False,
        ),
    },
    {
        "key": "dcx_full",
        "label": "DCX Full",
        "mode": "dcx",
        "memory": MemoryConfig(
            use_skill=True,
            use_experience=True,
            use_task_decomposition=True,
            use_dynamic_state_refresh=True,
        ),
    },
]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _serialize_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(spec)
    if isinstance(payload.get("memory"), MemoryConfig):
        payload["memory"] = vars(payload["memory"])
    return payload


def _load_done_results(path: str) -> Dict[Any, Dict[str, Any]]:
    if not os.path.isfile(path):
        return {}
    results: Dict[Any, Dict[str, Any]] = {}
    for item in read_from_pickle_file(path):
        if isinstance(item, dict):
            results.update(item)
    return results


def _set_seed(seed: int) -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def _set_llm_temperature(llm: CustomLLM, temperature: float) -> None:
    params = deepcopy(llm.get_parameters())
    params["temperature"] = float(temperature)
    llm.params = params


def _load_cases(args) -> Dict[str, Any]:
    hadm_info = {}
    hadm_info_eval = {}
    for pathology in args.pathologies:
        first_diag = load_hadm_from_file(
            f"{pathology}_hadm_info_first_diag",
            base_mimic=args.base_mimic,
        )
        for case_id, payload in first_diag.items():
            payload["pathology"] = pathology
        hadm_info.update(first_diag)

        clean = load_hadm_from_file(
            f"{pathology}_hadm_info_clean",
            base_mimic=args.base_mimic_eval,
        )
        for case_id, payload in clean.items():
            payload["pathology"] = pathology
        hadm_info_eval.update(clean)
    return hadm_info, hadm_info_eval


def _split_cases(hadm_info: Dict[Any, Dict[str, Any]], data_seed: int, test_num: int):
    items = list(hadm_info.items())
    random.seed(data_seed)
    random.shuffle(items)
    split_index = max(len(items) - test_num, 0)
    return items, split_index


def _resolve_eval_source(
    case_id: Any,
    patient: Dict[str, Any],
    hadm_info_eval: Dict[Any, Dict[str, Any]],
    phase: str,
) -> Dict[str, Any]:
    source = hadm_info_eval.get(case_id)
    if source is not None:
        return source

    logger.warning(
        f"Missing clean evaluation source for case {case_id} during {phase}; "
        "falling back to first_diag payload for per-case feedback."
    )
    return patient


def _build_common_runtime(args):
    tags = {
        "system_tag_start": args.system_tag_start,
        "user_tag_start": args.user_tag_start,
        "ai_tag_start": args.ai_tag_start,
        "system_tag_end": args.system_tag_end,
        "user_tag_end": args.user_tag_end,
        "ai_tag_end": args.ai_tag_end,
    }

    embeddings = HuggingFaceEmbeddings(
        model_name=args.embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )

    llm = CustomLLM(
        model_name=args.model_name,
        tags=tags,
        max_context_length=args.max_context_length,
        exllama=args.exllama,
        use_vllm=True,
        seed=args.seed,
        self_consistency=args.self_consistency,
        model=None,
        generator=None,
        tokenizer=None,
    )
    os.environ["DXEVOLVE_LAB_TEST_MAPPING_PATH"] = args.lab_test_mapping_path

    llm.load_model(
        args.base_models,
        api_model_name=args.api_model_name,
        api_base_url=args.api_base_url,
        api_key=args.api_key,
        tokenizer_path=args.tokenizer_path,
    )
    return tags, embeddings, llm


def _build_agent(
    args,
    llm,
    embeddings,
    tags,
    patient: Dict[str, Any],
    log_path: str,
    exp_store: Optional[ExperienceStore] = None,
    experience_index_path: Optional[str] = None,
    memory_controller: Optional[ClinicalMemoryController] = None,
    use_exp: bool = False,
    prompt_style: str = "dynamic",
):
    return build_agent_executor_ZeroShot(
        patient=patient,
        llm=llm,
        lab_test_mapping_path=args.lab_test_mapping_path,
        logfile=log_path,
        max_context_length=args.max_context_length,
        tags=tags,
        include_ref_range=args.include_ref_range,
        bin_lab_results=args.bin_lab_results,
        include_tool_use_examples=args.include_tool_use_examples,
        provide_diagnostic_criteria=args.provide_diagnostic_criteria,
        summarize=args.summarize,
        model_stop_words=args.stop_words,
        pubmed_api_key=args.pubmed_api_key,
        use_pubmed=args.use_pubmed,
        use_guidelines=args.use_guidelines,
        use_experience_search=use_exp,
        exp_store=exp_store,
        experience_index_path=experience_index_path or "./experience_faiss",
        embedding_model_name=args.embedding_model_name,
        embeddings=embeddings,
        init_store=None,
        summarize_observation=args.second_thought,
        encourage_guideline=args.gg,
        use_full_info=args.use_full_info,
        memory_controller=memory_controller,
        prompt_style=prompt_style,
    )


def _evaluate_case(
    source: Dict[str, Any],
    patient: Dict[str, Any],
    raw_result: Dict[str, Any],
) -> Dict[str, Any]:
    feedback = get_feedback(
        source=source,
        result=raw_result,
        patho=patient["pathology"],
        correctness_only=False,
    )
    feedback.update(raw_result)
    feedback.update(
        {
            "ground_truth": patient["pathology"],
            "correct": bool(feedback["scores"].get("Gracious Diagnosis", 0)),
            "message": feedback.get("message", ""),
            "clinician": feedback.get("clinician", ""),
        }
    )
    return feedback


def _run_baseline_experiment(
    args,
    spec,
    run_dir: str,
    items,
    split_index: int,
    hadm_info_eval: Dict[Any, Dict[str, Any]],
    llm,
    embeddings,
    tags,
) -> Dict[str, Any]:
    _ensure_dir(run_dir)
    results_path = join(run_dir, "results.pkl")
    log_path = join(run_dir, "run.log")
    progress_path = join(run_dir, "progress.json")
    _write_json(join(run_dir, "experiment.json"), _serialize_spec(spec))

    done_results = _load_done_results(results_path) if args.resume else {}
    exp_store = None
    if spec["use_exp"]:
        exp_store = ExperienceStore(
            embeddings=embeddings,
            persist_path=join(run_dir, "experience_faiss"),
        )

    handler_id = logger.add(log_path, enqueue=True, backtrace=True, diagnose=True)
    try:
        for idx, (case_id, patient) in enumerate(items):
            if case_id in done_results:
                continue
            phase = "accumulation" if idx < split_index else "evaluation"
            logger.info(f"[{spec['label']}] Processing patient: {case_id} ({phase})")
            _set_llm_temperature(llm, 0.1)
            agent_executor = _build_agent(
                args=args,
                llm=llm,
                embeddings=embeddings,
                tags=tags,
                patient=patient,
                log_path=log_path,
                exp_store=exp_store,
                experience_index_path=join(run_dir, "experience_faiss"),
                memory_controller=None,
                use_exp=spec["use_exp"],
                prompt_style="legacy",
            )
            raw = agent_executor(
                {
                    "input": patient["Patient History"].strip(),
                    "case_id": str(case_id),
                }
            )
            eval_source = _resolve_eval_source(case_id, patient, hadm_info_eval, phase)
            result = _evaluate_case(
                source=eval_source,
                patient=patient,
                raw_result=raw,
            )
            result["idx"] = idx
            result["phase"] = phase
            result["experiment"] = spec["key"]
            if phase == "accumulation" and spec["use_exp"]:
                exp_store = agent_executor.agent.construct_experience(result)
                result["experience_retrieval_records"] = exp_store.get_records()
                # Persist baseline DCP incrementally so long runs can resume
                # without losing the accumulated experience bank on interruption.
                exp_store.save()
            append_to_pickle_file(results_path, {case_id: result})
            _write_json(
                progress_path,
                {
                    "completed_cases": idx + 1,
                    "total_cases": len(items),
                    "last_case_id": case_id,
                    "phase": phase,
                },
            )
        if exp_store is not None:
            exp_store.save()
    finally:
        logger.remove(handler_id)
    return {
        "results_path": results_path,
        "run_dir": run_dir,
    }


def _run_dcx_experiment(
    args,
    spec,
    run_dir: str,
    items,
    split_index: int,
    hadm_info_eval: Dict[Any, Dict[str, Any]],
    llm,
    embeddings,
    tags,
) -> Dict[str, Any]:
    _ensure_dir(run_dir)
    results_path = join(run_dir, "results.pkl")
    log_path = join(run_dir, "run.log")
    progress_path = join(run_dir, "progress.json")
    _write_json(join(run_dir, "experiment.json"), _serialize_spec(spec))

    with open(args.lab_test_mapping_path, "rb") as f:
        lab_test_mapping_df = pickle.load(f)

    controller = ClinicalMemoryController(
        config=spec["memory"],
        llm=llm,
        tags=tags,
        state_builder=EncounterStateBuilder(lab_test_mapping_df=lab_test_mapping_df),
        embeddings=embeddings,
        persist_dir=join(run_dir, "knowledge"),
    )

    done_results = _load_done_results(results_path) if args.resume else {}
    handler_id = logger.add(log_path, enqueue=True, backtrace=True, diagnose=True)
    try:
        for idx, (case_id, patient) in enumerate(items):
            if case_id in done_results:
                continue
            phase = "accumulation" if idx < split_index else "evaluation"
            logger.info(f"[{spec['label']}] Processing patient: {case_id} ({phase})")

            rollout_results: List[Dict[str, Any]] = []
            temps = build_rollout_temperatures(args.dcx_rollouts)
            rollout_limit = 1 if phase != "accumulation" else len(temps)

            for rollout_index, temperature in enumerate(temps[:rollout_limit]):
                if rollout_index > 0 and not need_additional_rollouts(rollout_results[0]):
                    break
                rollout_case_id = f"{case_id}_r{rollout_index}"
                controller.start_case(
                    case_id=rollout_case_id,
                    patient_history=patient["Patient History"].strip(),
                    patient=patient,
                )
                _set_llm_temperature(llm, temperature)
                agent_executor = _build_agent(
                    args=args,
                    llm=llm,
                    embeddings=embeddings,
                    tags=tags,
                    patient=patient,
                    log_path=log_path,
                    exp_store=None,
                    experience_index_path=None,
                    memory_controller=controller,
                    use_exp=False,
                    prompt_style="dynamic",
                )
                raw = agent_executor(
                    {
                        "input": patient["Patient History"].strip(),
                        "case_id": rollout_case_id,
                    }
                )
                eval_source = _resolve_eval_source(case_id, patient, hadm_info_eval, phase)
                result = _evaluate_case(
                    source=eval_source,
                    patient=patient,
                    raw_result=raw,
                )
                result["rollout_index"] = rollout_index
                result["temperature"] = temperature
                result["clinical_xskill"] = controller.finalize_case(rollout_case_id)
                rollout_results.append(result)

            official_result = deepcopy(rollout_results[0])
            official_result["idx"] = idx
            official_result["phase"] = phase
            official_result["experiment"] = spec["key"]
            official_result["all_rollouts"] = [
                {
                    "rollout_index": item["rollout_index"],
                    "temperature": item["temperature"],
                    "scores": item["scores"],
                    "message": item.get("message", ""),
                    "clinical_xskill": item.get("clinical_xskill", {}),
                }
                for item in rollout_results
            ]

            if phase == "accumulation":
                critique = update_knowledge_from_rollouts(
                    controller=controller,
                    case_id=case_id,
                    pathology=patient["pathology"],
                    patient_history=patient["Patient History"].strip(),
                    rollouts=rollout_results,
                )
                official_result["knowledge_update"] = critique

            append_to_pickle_file(results_path, {case_id: official_result})
            _write_json(
                progress_path,
                {
                    "completed_cases": idx + 1,
                    "total_cases": len(items),
                    "last_case_id": case_id,
                    "phase": phase,
                    "knowledge_dir": join(run_dir, "knowledge"),
                },
            )
        controller.save()
    finally:
        logger.remove(handler_id)
    return {
        "results_path": results_path,
        "run_dir": run_dir,
        "knowledge_dir": join(run_dir, "knowledge"),
    }


def _build_suite_parser():
    parser = build_parser()
    parser.description = "Run the full DxEvolve / DCX clinical_xskill experiment suite."
    parser.set_defaults(use_pubmed=False, use_guidelines=False, use_full_info=False, test_num=400)
    parser.add_argument("--suite_root", type=str, default="./clinical_xskill_runs")
    parser.add_argument("--suite_name", type=str, default=None)
    parser.add_argument("--dcx_rollouts", type=int, default=3)
    parser.add_argument("--resume", type=lambda x: str(x).lower() != "false", default=True)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=[spec["key"] for spec in EXPERIMENT_SPECS],
    )
    return parser


def run_suite(args):
    _set_seed(args.seed)
    hadm_info, hadm_info_eval = _load_cases(args)
    items, split_index = _split_cases(hadm_info, args.data_seed, args.test_num)
    tags, embeddings, llm = _build_common_runtime(args)

    if args.suite_name:
        suite_name = args.suite_name
    else:
        suite_name = f"clinical_xskill_suite_{args.model}_{datetime.now().strftime('%d-%m-%Y_%H-%M-%S')}"
    suite_dir = join(args.suite_root, suite_name)
    _ensure_dir(suite_dir)
    stop_after_first_flag = join(suite_dir, '.stop_after_first_experiment')

    manifest = {
        "suite_name": suite_name,
        "suite_dir": suite_dir,
        "split_index": split_index,
        "test_num": args.test_num,
        "experiments": {},
    }
    _write_json(join(suite_dir, "suite_config.json"), vars(args))

    for spec in EXPERIMENT_SPECS:
        if spec["key"] not in set(args.experiments):
            continue
        run_dir = join(suite_dir, spec["key"])
        if spec["mode"] == "baseline":
            info = _run_baseline_experiment(
                args=args,
                spec=spec,
                run_dir=run_dir,
                items=items,
                split_index=split_index,
                hadm_info_eval=hadm_info_eval,
                llm=llm,
                embeddings=embeddings,
                tags=tags,
            )
        else:
            info = _run_dcx_experiment(
                args=args,
                spec=spec,
                run_dir=run_dir,
                items=items,
                split_index=split_index,
                hadm_info_eval=hadm_info_eval,
                llm=llm,
                embeddings=embeddings,
                tags=tags,
            )
        manifest["experiments"][spec["key"]] = {
            "label": spec["label"],
            "mode": spec["mode"],
            **info,
        }
        _write_json(join(suite_dir, "manifest.json"), manifest)

        if os.path.exists(stop_after_first_flag):
            logger.info(
                f"Stop-after-first-experiment flag detected at {stop_after_first_flag}; stopping suite after {spec['key']}."
            )
            break

    return manifest


if __name__ == "__main__":
    parser = _build_suite_parser()
    args = parser.parse_args()

    model_cfg = load_model_cfg(args.model, MODEL_CFG_DIR)
    args = apply_model_cfg_to_args(args, model_cfg)
    if args.stop_words is None:
        args.stop_words = []

    run_suite(args)
