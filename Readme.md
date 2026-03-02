# Empirical Interaction Propagation (EIP)

## Overview

- **RankLLM** is a difficulty-aware ranking method: it takes a response matrix (which models got which questions right/wrong) and computes model abilities and question difficulties via a bipartite random-walk process. Outputs are model scores and question difficulties suitable for analysis and benchmarking.
- **MetaBench** is a unified benchmark: one question set, multiple models, and a shared **response matrix** (one row per question, one column per model, values 0/1 for incorrect/correct). The response matrix is the main input to RankLLM and to downstream experiments.

This repository contains the benchmark orchestration (MetaBench, HellaSwag, etc.), the RankLLM algorithm, scripts to build the response matrix from per-model result files, and optional experiment/analysis scripts and figures.

## Environment variables

Set these in a `.env` file (copy from `.env.example`) or in your shell. **Do not commit API keys.**

| Variable | Description | Example |
|----------|-------------|---------|
| `METABENCH_ROOT` | Repository root; used for Benchmark, API, config, and logs. | `/path/to/Metabench` |
| `RANKLLM_INPUT` | Default path to the response-matrix JSONL file. | `data/response_matrix.jsonl` |
| `RANKLLM_OUTPUT_DIR` | Default directory for RankLLM model/question score outputs. | `data` |
| `OPENAI_API_KEY` | OpenAI API key (for benchmark inference). | (set in env only) |
| `GOOGLE_API_KEY` | Google API key (for Gemini benchmark inference). | (set in env only) |
| `DEEPSEEK_API_KEY` | DeepSeek API key (for DeepSeek benchmark inference). | (set in env only) |

See `.env.example` for a template.

## Installation

1. Clone the repository and enter it:
   ```bash
   git clone https://github.com/yourusername/Metabench.git
   cd Metabench
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Copy the env template and set at least `METABENCH_ROOT` (and API keys if you will run benchmarks):
   ```bash
   cp .env.example .env
   # Edit .env: set METABENCH_ROOT to the repo path and add API keys as needed.
   ```

## How to run RankLLM

- **Input**: A response-matrix file in MAIN_0125-style JSONL (see [Response matrix format](#response-matrix-format) below). One JSON object per line; each object has `metabench_id`, `original_benchmark`, `original_id`, and one key per model with value `0` or `1`.
- **Output**: Under the chosen output directory, RankLLM writes:
  - `RankLLM_Model_difficulty.json` — model performance scores (JSONL: `model_id`, `performance`).
  - `RankLLM_question_difficulty.json` — question difficulties (JSONL).

**Command (from repo root):**

```bash
python -m rankllm.rankllm --input data/response_matrix.jsonl --output-dir data [--no-gpu] [--damping 0.85]
```

Optional: `--model-info rankllm/model_info.json` to restrict to models in that file; `--no-gpu` to force CPU; `--damping` for the random-walk damping factor (default 0.85).

## How to run benchmarks

- **Benchmark code** lives under `Benchmark/`: `MetaBench.py`, `Hellaswag.py`, `Benchmarks.py`. They load data, generate prompts, and define result layout.
- **Inference** is run via the API runners in `API/` (e.g. `OpenAI_family.py`, `Gemini_family.py`, `Deepseek_family.py`), which use `ModelAPI` and read API keys from the environment.
- **Results** are written under the base path (from `METABENCH_ROOT` or repo root), e.g. `Benchmark/Metabench/result/` for MetaBench. Per-model result files are typically named like `Metabench_<model>_res.json` or `{model}_res.json`.

Run a benchmark (example for Gemini):

```bash
python API/Gemini_family.py
```

See `AGENTS.md` and `Benchmark/Readme.md` for more details.

## How to parse benchmark results into a response matrix

Per-model result files must expose at least:

- An identifier per sample (e.g. `guid` or `q_id`) that can be aligned to the canonical question list.
- A correctness field: either `is_equal` (0/1) or a way to derive it from `pred` and the label.

**Command:**

```bash
python scripts/build_response_matrix.py --questions Benchmark/Metabench/data/MetaBench_test.json --results-dir Benchmark/Metabench/result --output data/response_matrix.jsonl
```

This produces a single JSONL file in MAIN_0125-style format: one line per question, with `metabench_id`, `original_benchmark`, `original_id`, and one column per model with value `0` or `1`. See the script docstring for the exact expected schema of the per-model JSON files.

## Full pipeline (end-to-end)

1. Set environment variables (e.g. copy `.env.example` to `.env`, set `METABENCH_ROOT` and API keys).
2. Run benchmarks: execute the API runners for each model so that per-model result JSONs are written under the result directory.
3. Build the response matrix:
   ```bash
   python scripts/build_response_matrix.py --questions Benchmark/Metabench/data/MetaBench_test.json --results-dir Benchmark/Metabench/result --output data/response_matrix.jsonl
   ```
4. Run RankLLM:
   ```bash
   python -m rankllm.rankllm --input data/response_matrix.jsonl --output-dir data
   ```
5. (Optional) Run experiments or figures under `experiments/` using `data/` and the RankLLM outputs (e.g. `data/RankLLM_Model_difficulty.json`, `data/response_matrix.jsonl`).

## Response matrix format (MAIN_0125-style)

- One JSON object per line (JSONL).
- Each object has:
  - `metabench_id`, `original_benchmark`, `original_id` — question metadata.
  - One key per model; value `0` (incorrect) or `1` (correct).

Row order should match the canonical question list (e.g. from `MetaBench_test.json`) so that IDs align across scripts.

## Repository layout

```
Metabench/
  .env.example           # Env var template
  Readme.md              # This file
  requirements.txt
  setup.py
  AGENTS.md              # Repo and agent guidelines
  config/                # Paths (paths.py), utils, prompt, pred_extraction, math_judger, logging
  rankllm/               # RankLLM entry point: rankllm.py (CLI), model_info.json (optional)
  Benchmark/             # Datasets and orchestration (MetaBench, HellaSwag, etc.); data under Benchmark/Metabench/data/
  scripts/               # build_response_matrix.py (per-model results → response matrix JSONL)
  experiments/           # Algorithm, analysis, baselines, simulations, figures (optional)
  data/                  # Shared data: response_matrix.jsonl, RankLLM outputs, other artifacts
  API/                   # Model wrappers and batch runners (OpenAI, Gemini, DeepSeek, etc.)
```

## License and acknowledgments

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

Acknowledgments: HellaSwag dataset (Rowan Zellers et al.); OpenAI, Google Gemini, and DeepSeek for model APIs; and all contributors to this repository.
