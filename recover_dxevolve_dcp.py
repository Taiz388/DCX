import argparse
import json
import os
import pickle
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from loguru import logger

from agents.agent import CustomZeroShotAgent
from run import apply_model_cfg_to_args, build_parser, load_model_cfg
from run_clinical_xskill import MODEL_CFG_DIR, _build_common_runtime
from tools.retrieve import ExperienceStore


def _load_pickle_stream(path: Path):
    items = []
    with path.open("rb") as f:
        try:
            while True:
                items.append(pickle.load(f))
        except EOFError:
            pass
    return items


def _dump_pickle_stream(path: Path, items):
    with path.open("wb") as f:
        for item in items:
            pickle.dump(item, f)


def _extract_case_payload(item):
    if not isinstance(item, dict) or len(item) != 1:
        return None, None
    case_id = next(iter(item.keys()))
    return case_id, item[case_id]


def main():
    parser = build_parser()
    parser.description = "Recover a full DxEvolve DCP index from saved accumulation results."
    parser.add_argument("--suite_dir", type=str, required=True)
    parser.add_argument("--experiment", type=str, default="dxevolve")
    parser.add_argument("--backup_suffix", type=str, default=None)
    args = parser.parse_args()

    model_cfg = load_model_cfg(args.model, MODEL_CFG_DIR)
    args = apply_model_cfg_to_args(args, model_cfg)
    if args.stop_words is None:
        args.stop_words = []

    suite_dir = Path(args.suite_dir)
    run_dir = suite_dir / args.experiment
    results_path = run_dir / "results.pkl"
    progress_path = run_dir / "progress.json"
    run_log_path = run_dir / "run.log"
    exp_dir = run_dir / "experience_faiss"
    ts = args.backup_suffix or time.strftime("%Y%m%d_%H%M%S", time.gmtime())

    recovery_log = suite_dir / f"{args.experiment}_recovery_{ts}.log"
    logger.remove()
    logger.add(recovery_log, enqueue=True, backtrace=True, diagnose=True)
    logger.info("Starting DCP recovery for {}", run_dir)

    items = _load_pickle_stream(results_path)
    accumulation_items = []
    for item in items:
        case_id, payload = _extract_case_payload(item)
        if payload is None:
            continue
        if payload.get("phase") == "accumulation":
            accumulation_items.append(item)

    if len(accumulation_items) != 2000:
        logger.warning("Expected 2000 accumulation cases, found {}", len(accumulation_items))
    if not accumulation_items:
        raise RuntimeError("No accumulation cases found; aborting recovery.")

    accumulation_payloads = []
    for item in accumulation_items:
        case_id, payload = _extract_case_payload(item)
        accumulation_payloads.append((case_id, payload))
    accumulation_payloads.sort(key=lambda kv: kv[1].get("idx", 10**9))

    tags, embeddings, llm = _build_common_runtime(args)

    temp_exp_dir = run_dir / f"experience_faiss_rebuilt_tmp_{ts}"
    if temp_exp_dir.exists():
        shutil.rmtree(temp_exp_dir)

    store = ExperienceStore(embeddings=embeddings, persist_path=str(temp_exp_dir))
    agent_stub = SimpleNamespace(
        tags=tags,
        llm_chain=SimpleNamespace(llm=llm),
        max_context_length=args.max_context_length,
        experience_store=store,
    )

    total = len(accumulation_payloads)
    for idx, (case_id, payload) in enumerate(accumulation_payloads, start=1):
        CustomZeroShotAgent.construct_experience(agent_stub, payload)
        if idx % 25 == 0 or idx == total:
            store.save()
            ntotal = int(getattr(store.vs.index, "ntotal", 0)) if store.vs is not None else 0
            logger.info("Recovered {}/{} accumulation cases into DCP (faiss_ntotal={})", idx, total, ntotal)

    final_ntotal = int(getattr(store.vs.index, "ntotal", 0)) if store.vs is not None else 0
    logger.info("Finished DCP rebuild with faiss_ntotal={}", final_ntotal)

    old_exp_backup = run_dir / f"experience_faiss_pre_recovery_{ts}"
    if exp_dir.exists():
        if old_exp_backup.exists():
            shutil.rmtree(old_exp_backup)
        shutil.move(str(exp_dir), str(old_exp_backup))
    shutil.move(str(temp_exp_dir), str(exp_dir))

    results_backup = run_dir / f"results_pre_recovery_{ts}.pkl"
    progress_backup = run_dir / f"progress_pre_recovery_{ts}.json"
    shutil.copy2(results_path, results_backup)
    shutil.copy2(progress_path, progress_backup)

    trimmed_results_tmp = run_dir / f"results_accumulation_only_tmp_{ts}.pkl"
    _dump_pickle_stream(trimmed_results_tmp, accumulation_items)
    os.replace(trimmed_results_tmp, results_path)

    last_case_id, last_payload = accumulation_payloads[-1]
    progress_payload = {
        "completed_cases": len(accumulation_items),
        "total_cases": 2400,
        "last_case_id": last_case_id,
        "phase": "accumulation",
    }
    with progress_path.open("w", encoding="utf-8") as f:
        json.dump(progress_payload, f, ensure_ascii=False, indent=2)

    with run_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"\n{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} | INFO | recovery | "
            f"Rebuilt DCP from {len(accumulation_items)} accumulation cases; "
            f"reset evaluation to start with faiss_ntotal={final_ntotal}.\n"
        )

    logger.info("Recovery complete. results.pkl trimmed to accumulation-only and progress reset.")
    print(json.dumps({
        "suite_dir": str(suite_dir),
        "experiment": args.experiment,
        "accumulation_cases": len(accumulation_items),
        "faiss_ntotal": final_ntotal,
        "results_path": str(results_path),
        "progress_path": str(progress_path),
        "recovery_log": str(recovery_log),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
