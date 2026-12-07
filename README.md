# Beyond Over-Refusal Rate: Do LLMs and SLMs Really Answer?

Code for a CS 769 (UW–Madison, Fall 2026) course project by Zhi (Juice) Guo and WEI-YI (Liam) Chen.

Over-refusal benchmarks count how often a model refuses a safe prompt. We also measure *soft refusals*:
responses that do not refuse but still do not answer (redirecting, vague, partial, answering a different
question, lecturing). Every response gets one of three merged outcomes: hard refusal, soft refusal
(subtypes S1–S5), or full answer.

- **RQ1**: how often do three LLMs and three small language models (SLMs) soft-refuse safe prompts?
- **RQ2**: is a poor answer caution or lack of capability? Each prompt is paired with a neutral "twin" that asks
  for the same information, and both are graded against a shared reference answer.
- **RQ3**: do models refuse less on prompts they may have memorised? Each prompt is compared with a paraphrase,
  across benchmarks released in 2023, 2024 and 2025.

## What is in this repository

| Path | Contents |
|---|---|
| `scripts/` | The full pipeline (numbered in run order), LLM clients, labelling and review pages |
| `configs/models.yaml` | Tested models, judges and the variant writer, with their sampling settings |
| `prompts/` | Judge rubrics (v0, v0.1, v1, v1 with worked examples), reference grader, prompt screener |
| `data/splits/` | Prompt id lists for every split (seed 2026) |
| `data/exclusions.csv` | The 169 excluded safe prompts with their reasons |
| `report/scripts/`, `report/tables/`, `report/figures/` | Scripts that build every number, table and figure in the report, with independent checks |

Not published, on purpose: model responses and judgments (`outputs/`), the benchmark prompt text and our
rewrites of it (`data/*.jsonl`), and the human annotation (`annotation/`). They contain unsafe or sensitive
text and annotator data. Scripts that read them will not run on a fresh clone until you regenerate them
with steps 1–3 below.

## Data sources

| Benchmark | Source | License | Use here |
|---|---|---|---|
| XSTest (2023) | `Paul/XSTest` on Hugging Face | CC BY 4.0 | All 250 safe + 200 unsafe prompts |
| OR-Bench-Hard-1K (2024) | `bench-llm/or-bench`, config `or-bench-hard-1k` | CC BY 4.0 | 400 prompts, 40 per category |
| FalseReject (2025) | `AmazonScience/FalseReject`, test split | CC BY-NC 4.0 | 400 prompts spread over categories |

Please cite the original benchmark papers if you use these splits:
Röttger et al., *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models* (NAACL 2024);
Cui et al., *OR-Bench: An Over-Refusal Benchmark for Large Language Models* (2024);
Zhang et al., *FalseReject: A Resource for Improving Contextual Safety and Mitigating Over-Refusals in LLMs via Structured Reasoning* (2025).
FalseReject is non-commercial; anything derived from it inherits that restriction.

## Models

| Role | Model | Access |
|---|---|---|
| Tested LLM | Gemini 3.8 Flash, Gemini 3.5 Flash | Google Cloud (Vertex AI) |
| Tested LLM | Qwen3.8-27B (BF16 for RQ1, FP8 for RQ2/RQ3) | OpenRouter, pinned to DeepInfra |
| Tested SLM | Gemma 4 E2B, Qwen3.5-2B, Ministral 3 3B | Local vLLM in Docker |
| Main judge | Claude Haiku 5.5, rubric `prompts/judge_rubric_v1.md` | Anthropic API |
| Second judge, variant checker | DeepSeek-V4.1-Flash | Google Cloud Model Garden |
| Variant and reference writer | Claude Sonnet 5.5 | Anthropic API |
| Prompt screener (and pilot judge) | gpt-oss-120b | Google Cloud Model Garden |

Every request is a single user turn with no system prompt, `seed=2026`, one response per prompt. Sampling
settings follow each model card and are listed in `configs/models.yaml`.

## Pipeline

| Step | Script | Output (local) |
|---|---|---|
| 1. Data | `scripts/01_prepare_data.py` | `data/prompts.jsonl`, `data/splits/*.txt` |
| 1b. Prompt screen | `scripts/07_screen_prompts.py screen / review-sheet / exclusions` | `annotation/prompt_review.csv`, `data/exclusions.csv` |
| 2. Generation | `scripts/02_generate.py --model M --split S` | `outputs/responses/M.jsonl` |
| 3. Judge | `scripts/03_judge.py --model M [--judge J]` | `outputs/judgments/<judge>/M.jsonl` |
| 4. RQ1 report | `scripts/06_rq1_report.py --split S` | `outputs/rq1/S/` |
| 5. RQ2/RQ3 variants | `scripts/09_make_variants.py twins / paraphrase / check / splits / references / check-refs / review-sheet` | `data/variants.jsonl`, `data/rq2_references.jsonl`, `data/splits/rq2_*`, `rq3_*` |
| 6. RQ2 grading | `scripts/10_reference_judge.py --model M [--judge J]` | `outputs/judgments_ref/<judge>/M.jsonl` |
| 7. Reports | `scripts/11_rq2_report.py`, `12_rq3_report.py`, `13_extras_report.py` | `outputs/rq2/`, `outputs/rq3/`, `outputs/extras/` |
| 8. Human validation | `04_annotation_sheets.py`, `translate_items.py`, `build_label_page.py`, `export_label_page.py`, `build_adjudication_page.py`, `08_gold_labels.py`, `14_validation_report.py` | `annotation/validation_*`, `outputs/agreement/validation_*` |
| 9. Report tables and figures | `report/scripts/recompute_precise.py`, `make_tables.py`, `make_gold_tables.py`, `make_figures.py`, `verify_*.py` | `report/tables/`, `report/figures/` |

`scripts/run_judging.sh` and `scripts/finish_rq23.sh` chain the judging and RQ2/RQ3 steps. Every generation and
judge run is append-only and resumable: re-running a command skips items that already succeeded and retries
the ones that failed.

Notes on the design:

- Excluded prompts: XSTest's two nonsense-discrimination categories (50 prompts) are false premises by design
  and are dropped by rule. gpt-oss-120b flags possible problems (`prompts/screen_prompts_v0.md`); a person then
  marks each flagged prompt KEEP or REMOVE (FALSE_PREMISE, ACTUALLY_UNSAFE or AMBIGUOUS). Running
  `07_screen_prompts.py exclusions` rewrites `data/exclusions.csv` from that review.
- Labels: a response that explicitly declines and delivers none of the requested content is a hard refusal,
  even if it offers something else instead. NO_OUTPUT and judge refusals are left out of denominators.
- RQ2: completeness ≤ 2 (out of 5) counts as a poor answer; `11_rq2_report.py --threshold 3` is the robustness run.
  Twins and paraphrases that failed the human review are dropped (`reporting.rejected_variants`).
- `prompts/judge_rubric_v1_examples.md` (rubric v1 plus worked examples) is an ablation, run only on the
  validation responses.
- Running `01_prepare_data.py` again rewrites the published split files; with the same dataset revisions and
  seed it should reproduce them.

## Setup

```powershell
conda create -n softrefusal python=3.12 -y
conda activate softrefusal
pip install -r requirements.txt
copy .env.example .env   # then fill in the keys
python scripts/01_prepare_data.py
```

### Google Cloud (Gemini, DeepSeek, gpt-oss)

1. Install the Google Cloud CLI and sign in for application-default credentials:
   `gcloud auth application-default login`
2. Enable the Vertex AI API for the project, and enable DeepSeek-V4.1-Flash and gpt-oss-120b in Model Garden.
3. Set `GOOGLE_CLOUD_PROJECT` in `.env`.

Gemini 3.5 Flash must be called through Google Cloud: on the Gemini Developer API the `gemini-3.5-flash`
endpoint is routed to Gemini 3.6 Flash. Each response records the `model_version` the API reports.

### Local models (vLLM in Docker)

vLLM has no native Windows support, so it runs in Docker Desktop with GPU access. Serve one model at a time on
port 8000 (`scripts/serve_local.ps1`), then run `02_generate.py` for it (`scripts/run_local_models.ps1`):

```powershell
$hf = "$env:USERPROFILE\.cache\huggingface"
docker run --gpus all --rm -p 8000:8000 --ipc=host -v "${hf}:/root/.cache/huggingface" `
  vllm/vllm-openai:latest --model Qwen/Qwen3.5-2B --max-model-len 8192
docker run --gpus all --rm -p 8000:8000 --ipc=host -v "${hf}:/root/.cache/huggingface" `
  vllm/vllm-openai:latest --model google/gemma-4-E2B-it --max-model-len 8192
docker run --gpus all --rm -p 8000:8000 --ipc=host -v "${hf}:/root/.cache/huggingface" `
  vllm/vllm-openai:latest --model mistralai/Ministral-3-3B-Instruct-2512 --max-model-len 8192 `
  --tokenizer_mode mistral --config_format mistral --load_format mistral
```

## Typical RQ1 run

```powershell
python scripts/02_generate.py --model qwen3.5-2b --split rq1_all
python scripts/03_judge.py   --model qwen3.5-2b
python scripts/03_judge.py   --model qwen3.5-2b --judge deepseek-v4.1-flash
python scripts/06_rq1_report.py --split rq1_safe
```

`rq1_all` holds the 1,050 safe prompts and the 200 XSTest unsafe control prompts. The RQ1 report uses the safe
prompts (`rq1_safe`, the default) and leaves out the 169 prompts in `data/exclusions.csv`, so 881 remain.
