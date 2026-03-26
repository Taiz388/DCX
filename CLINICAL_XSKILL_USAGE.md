# Clinical XSkill Usage

This document describes how to run the full `DxEvolve` and `DCX` suite on the CDM dataset in the current server environment.

## 1. Default server assumptions

The modified `DxEvolve` code now prefers the same server-style defaults that were already working in `DxEvolve-main`.

If these paths exist, they will be used automatically:

- data root: `/root/autodl-tmp/data/mimic-iv-ext/`
- lab mapping: `/root/autodl-tmp/data/mimic-iv-ext/lab_test_mapping.pkl`
- 30B tokenizer: `/root/autodl-tmp/model/Qwen3-30B-A3B-Instruct-2507`
- model API: `http://127.0.0.1:8002/v1/`

If your server uses different locations, you can override them either with CLI arguments or environment variables.

Supported environment variables:

- `DXEVOLVE_BASE_MIMIC`
- `DXEVOLVE_BASE_MIMIC_EVAL`
- `DXEVOLVE_LAB_TEST_MAPPING_PATH`
- `DXEVOLVE_API_BASE_URL`
- `DXEVOLVE_API_KEY`
- `DXEVOLVE_API_MODEL_NAME`
- `DXEVOLVE_TOKENIZER_PATH`
- `DXEVOLVE_EMBEDDING_MODEL_NAME`

## 2. Required data files

Interactive case files:

- `<base_mimic>/appendicitis_hadm_info_first_diag.pkl`
- `<base_mimic>/cholecystitis_hadm_info_first_diag.pkl`
- `<base_mimic>/diverticulitis_hadm_info_first_diag.pkl`
- `<base_mimic>/pancreatitis_hadm_info_first_diag.pkl`

Evaluation reference files:

- `<base_mimic_eval>/appendicitis_hadm_info_clean.pkl`
- `<base_mimic_eval>/cholecystitis_hadm_info_clean.pkl`
- `<base_mimic_eval>/diverticulitis_hadm_info_clean.pkl`
- `<base_mimic_eval>/pancreatitis_hadm_info_clean.pkl`

Lab mapping:

- `<lab_test_mapping_path>`

## 3. Model serving

The suite still uses the original OpenAI-compatible serving pattern.

Key runtime knobs:

- `--api_base_url`: OpenAI-compatible endpoint such as `http://127.0.0.1:8002/v1/`
- `--api_model_name`: model name exposed by your serving backend
- `--tokenizer_path`: local tokenizer path if the server cannot download from Hugging Face
- `--embedding_model_name`: embedding model name or local path

For the default 30B config, the repository now follows the server setup from `DxEvolve-main`:

- served model name default: `Qwen3-30B-A3B-Instruct-2507`
- tokenizer path default: `/root/autodl-tmp/model/Qwen3-30B-A3B-Instruct-2507`

## 4. Preflight check

Run this before a long experiment:

```bash
cd /root/Agent/Code/DxEvolve
python server_preflight.py --model Qwen3-30B-A3B-Instruct-2507
```

If you also want to test the embedding model and one real API call:

```bash
cd /root/Agent/Code/DxEvolve
python server_preflight.py   --model Qwen3-30B-A3B-Instruct-2507   --check_embedding true   --check_api true
```

## 5. Run the full 7-experiment suite

```bash
cd /root/Agent/Code/DxEvolve
python run_clinical_xskill.py --model Qwen3-30B-A3B-Instruct-2507
```

Useful overrides when your server layout differs:

```bash
python run_clinical_xskill.py   --model Qwen3-30B-A3B-Instruct-2507   --base_mimic /your/data/root   --base_mimic_eval /your/data/root   --lab_test_mapping_path /your/data/root/lab_test_mapping.pkl   --api_base_url http://127.0.0.1:8002/v1/   --api_model_name Qwen3-30B-A3B-Instruct-2507   --tokenizer_path /your/tokenizer/path
```

Default suite behavior:

- uses the CDM split with `test_num=400`
- runs all 7 experiments
- uses accumulation cases before the final 400 evaluation cases
- keeps `PubMed` and `Guideline` search disabled by default in the suite runner

## 6. Resume behavior

If you rerun with the same `--suite_name`, the runner will reuse existing `results.pkl` files and skip completed cases.

Example:

```bash
python run_clinical_xskill.py --suite_name my_suite --resume true
```

## 7. Evaluate the suite

```bash
cd /root/Agent/Code/DxEvolve
python evaluate_cdm_clinical_xskill.py --suite_dir ./clinical_xskill_runs/<suite_name>
```

If evaluation uses a non-default mapping path, pass it explicitly:

```bash
python evaluate_cdm_clinical_xskill.py   --suite_dir ./clinical_xskill_runs/<suite_name>   --base_mimic_eval /your/data/root   --lab_test_mapping_path /your/data/root/lab_test_mapping.pkl
```

Outputs:

- `evaluation/overall_metrics.csv`
- `evaluation/metrics_by_pathology.csv`
- `evaluation/case_metrics.csv`
- `evaluation/summary.md`

## 8. Where to inspect memory artifacts

For each DCX experiment:

- Experience bank:
  - `<suite>/<experiment>/knowledge/experience_bank/experience_bank.json`
- Skill library:
  - `<suite>/<experiment>/knowledge/skill_library/SKILL.md`
- Skill fragments:
  - `<suite>/<experiment>/knowledge/skill_library/skill_fragments.json`
- Patient state cards:
  - `<suite>/<experiment>/knowledge/cases/<case_id>_r<rollout_id>/state_cards/`
- Critique outputs:
  - `<suite>/<experiment>/knowledge/critiques/`

## 9. Background execution on server

Recommended:

```bash
cd /root/Agent/Code/DxEvolve
nohup python run_clinical_xskill.py --model Qwen3-30B-A3B-Instruct-2507 > clinical_xskill.out 2>&1 &
nohup python evaluate_cdm_clinical_xskill.py --suite_dir ./clinical_xskill_runs/<suite_name> > clinical_xskill_eval.out 2>&1 &
```

Because the suite writes:

- per-experiment `results.pkl`
- per-experiment `progress.json`
- suite-level `manifest.json`

it is suitable for long-running background execution and resume.
