# Repository Guidelines

## Project Structure & Module Organization
- `API/`: Model wrappers and batch runners (`ModelAPI.py`, `OpenAI_family.py`, `Gemini_family.py`, `Deepseek_family.py`, `Models.py`).
- `Benchmark/`: Datasets and orchestration (`Hellaswag.py`, `MetaBench.py`, `Benchmarks.py`); outputs under `Benchmark/<dataset>/results` and `Benchmark/Metabench/result`.
- `config/`: Utilities (`Servers.py`, `utils.py`, `prompt.py`, `pred_extraction.py`, `math_judger.py`). Path roots are resolved via `Servers.py` (local defaults to repo root).
- `Evaluation/`: CoT evaluation managers. `Experiments/`: analysis scripts and figures. `log/`: runtime logs.

## Build, Test, and Development Commands
- Setup
  - `python -m venv venv && source venv/bin/activate`
  - `pip install -r requirements.txt`
- Quick runs (HellaSwag)
  - `python API/OpenAI_family.py`
  - `python API/Gemini_family.py`
  - `python API/Deepseek_family.py`
- Dataset sanity check: `python Benchmark/Hellaswag.py` (loads and prints a sample).
- Outputs and logs are written under the repo when running locally (see `config/Servers.py`).

## Coding Style & Naming Conventions
- Python 3.8+; 4‑space indentation; follow PEP 8; add type hints where practical.
- Names: modules/functions `lower_snake_case`, classes `CapWords`.
- Place new models in `API/` (subclass `ModelAPI` or add to `Models.py`); new datasets in `Benchmark/` (subclass `Benchmarks` or `CoTBench`).

## Testing Guidelines
- No formal test suite yet; prefer `pytest` with files under `tests/` (e.g., `test_hellaswag_extract.py`).
- Minimum smoke: dataset load, prompt generation, and answer extraction (e.g., `Hellaswag.answer_extract`). Seed few‑shot sampling when possible for reproducibility.

## Commit & Pull Request Guidelines
- Commits: short, imperative subjects (e.g., "add hellaswag prompt seed control"); keep related changes together.
- PRs include: purpose/scope, affected datasets/models, repro commands, paths to outputs (e.g., `Benchmark/hellaswag/results/gpt4o_res.json`), notable logs (`log/<model>.log`). Link issues when relevant.

## Security & Configuration Tips
- Do not commit API keys. Use env vars and read via `os.getenv` in `API/*_family.py` / `API/Models.py`.
  - Example: `export OPENAI_API_KEY=...`, `export GOOGLE_API_KEY=...`, `export DEEPSEEK_API_KEY=...`
- Keep large artifacts under the existing `results/` folders; avoid adding them to version control.

## Agent‑Specific Instructions
- New model: implement `client()` and `get_single_inference()` and reuse `batch_inference()`; log to `log/<model>.log` via `config/utils.setup_logging`.
- New benchmark: see `Benchmark/Detailed instruction on adding new Benchmark.md`; implement `load_data`, `generate_prompt`, `answer_extract`, `self_check`.
