import os
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings

from dataset.utils import load_hadm_from_file
from models.models import CustomLLM
from run import apply_model_cfg_to_args, build_parser, load_model_cfg

PATHOLOGIES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]


def _check(name: str, ok: bool, detail: str) -> None:
    status = "OK" if ok else "FAIL"
    print(f"[{status}] {name}: {detail}")


def _bool_arg(value: str) -> bool:
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def _path_exists(path_str: str) -> bool:
    return bool(path_str) and Path(path_str).exists()


def main() -> int:
    parser = build_parser()
    parser.description = "Validate DxEvolve server readiness before launching long experiments."
    parser.add_argument("--check_api", type=_bool_arg, default=False)
    parser.add_argument("--check_embedding", type=_bool_arg, default=False)
    args = parser.parse_args()

    model_cfg = load_model_cfg(args.model)
    args = apply_model_cfg_to_args(args, model_cfg)
    if args.stop_words is None:
        args.stop_words = []

    os.environ["DXEVOLVE_LAB_TEST_MAPPING_PATH"] = args.lab_test_mapping_path
    if args.api_base_url:
        os.environ["DXEVOLVE_API_BASE_URL"] = args.api_base_url
    if args.api_model_name:
        os.environ["DXEVOLVE_API_MODEL_NAME"] = args.api_model_name
    if args.api_key:
        os.environ["DXEVOLVE_API_KEY"] = args.api_key
    if args.tokenizer_path:
        os.environ["DXEVOLVE_TOKENIZER_PATH"] = args.tokenizer_path

    print("Resolved configuration:")
    print(f"  model={args.model}")
    print(f"  model_name={args.model_name}")
    print(f"  api_model_name={args.api_model_name or args.base_models}")
    print(f"  api_base_url={args.api_base_url or os.getenv('DXEVOLVE_API_BASE_URL') or 'http://127.0.0.1:8002/v1/'}")
    print(f"  tokenizer_path={args.tokenizer_path or os.getenv('DXEVOLVE_TOKENIZER_PATH') or '(auto)'}")
    print(f"  embedding_model_name={args.embedding_model_name}")
    print(f"  base_mimic={args.base_mimic}")
    print(f"  base_mimic_eval={args.base_mimic_eval}")
    print(f"  lab_test_mapping_path={args.lab_test_mapping_path}")
    print()

    failures = 0

    _check("Base mimic directory", _path_exists(args.base_mimic), args.base_mimic)
    if not _path_exists(args.base_mimic):
        failures += 1

    _check("Evaluation directory", _path_exists(args.base_mimic_eval), args.base_mimic_eval)
    if not _path_exists(args.base_mimic_eval):
        failures += 1

    _check("Lab mapping file", _path_exists(args.lab_test_mapping_path), args.lab_test_mapping_path)
    if not _path_exists(args.lab_test_mapping_path):
        failures += 1

    for pathology in PATHOLOGIES:
        try:
            first_diag = load_hadm_from_file(f"{pathology}_hadm_info_first_diag", base_mimic=args.base_mimic)
            _check(f"{pathology} first_diag", True, f"{len(first_diag)} cases")
        except Exception as exc:
            failures += 1
            _check(f"{pathology} first_diag", False, str(exc))

        try:
            clean = load_hadm_from_file(f"{pathology}_hadm_info_clean", base_mimic=args.base_mimic_eval)
            _check(f"{pathology} clean", True, f"{len(clean)} cases")
        except Exception as exc:
            failures += 1
            _check(f"{pathology} clean", False, str(exc))

    tags = {
        "system_tag_start": args.system_tag_start,
        "user_tag_start": args.user_tag_start,
        "ai_tag_start": args.ai_tag_start,
        "system_tag_end": args.system_tag_end,
        "user_tag_end": args.user_tag_end,
        "ai_tag_end": args.ai_tag_end,
    }

    try:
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
        llm.load_model(
            args.base_models,
            api_model_name=args.api_model_name,
            api_base_url=args.api_base_url,
            api_key=args.api_key,
            tokenizer_path=args.tokenizer_path,
        )
        vocab_size = getattr(llm.tokenizer, "vocab_size", None)
        _check("Tokenizer load", True, f"vocab_size={vocab_size}")
    except Exception as exc:
        failures += 1
        llm = None
        _check("Tokenizer load", False, str(exc))

    if args.check_embedding:
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=args.embedding_model_name,
                encode_kwargs={"normalize_embeddings": True},
            )
            vector = embeddings.embed_query("acute abdominal pain")
            _check("Embedding load", True, f"vector_dim={len(vector)}")
        except Exception as exc:
            failures += 1
            _check("Embedding load", False, str(exc))
    else:
        print("[SKIP] Embedding load: pass --check_embedding true to validate the embedding model")

    if args.check_api:
        if llm is None:
            failures += 1
            _check("API inference", False, "tokenizer/model client did not initialize")
        else:
            try:
                response = llm.model.chat.completions.create(
                    model=llm.api_model_name,
                    messages=[{"role": "user", "content": "Reply with OK only."}],
                    max_tokens=8,
                    temperature=0.0,
                )
                text = (response.choices[0].message.content or "").strip()
                _check("API inference", True, text or "(empty response)")
            except Exception as exc:
                failures += 1
                _check("API inference", False, str(exc))
    else:
        print("[SKIP] API inference: pass --check_api true to validate the served model endpoint")

    print()
    if failures:
        print(f"Preflight finished with {failures} failure(s).")
        return 1

    print("Preflight finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
