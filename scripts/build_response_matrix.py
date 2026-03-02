"""
Build a single response-matrix JSONL (MAIN_0125-style) from per-model result files.

Per-model result file schema (JSONL):
  Each line is a JSON object with at least:
  - guid: str (e.g. "EIP-0") or q_id: int — identifies the question
  - is_equal: int (0 or 1) — 1 if model answer is correct
  Alternatively: pred and label; we set 1 if pred == label else 0.

Question list schema (--questions, JSON or JSONL):
  Defines row order. Each item should have:
  - q_id: int (or id) — used to match with result rows
  - dataset: str — written as original_benchmark
  Optional: original_id; else q_id is used.

Output JSONL schema (MAIN_0125-style):
  One line per question: {"metabench_id": int, "original_benchmark": str, "original_id": int, "<model1>": 0|1, ...}
"""
import argparse
import json
import re
from pathlib import Path


def load_questions(path: str) -> list[dict]:
    """Load question list (JSON array or JSONL). Returns list of dicts."""
    path = Path(path)
    with open(path) as f:
        raw = f.read().strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.split("\n") if line.strip()]


def load_result_file(path: Path) -> list[dict]:
    """Load one per-model result file (JSONL)."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def q_id_from_result(item: dict) -> int | None:
    """Get question id from a result line (guid or q_id)."""
    if "q_id" in item:
        return int(item["q_id"])
    if "guid" in item:
        m = re.search(r"-(\d+)$", str(item["guid"]))
        if m:
            return int(m.group(1))
    return None


def correct_from_result(item: dict) -> int:
    """1 if correct, 0 otherwise."""
    if "is_equal" in item:
        return 1 if int(item["is_equal"]) else 0
    if "pred" in item and "label" in item:
        return 1 if item["pred"] == item["label"] else 0
    return 0


def model_name_from_filename(name: str) -> str:
    """e.g. EIP_gpt4o.json -> gpt4o; some_model_res.json -> some_model"""
    name = Path(name).stem
    for prefix in ("EIP_", "Metabench_"):
        if name.startswith(prefix):
            name = name.replace(prefix, "", 1)
            break
    if name.endswith("_res"):
        name = name[:-4]
    return name


def main():
    parser = argparse.ArgumentParser(
        description="Build response matrix JSONL from question list and per-model result files."
    )
    parser.add_argument(
        "--questions", "-q",
        required=True,
        help="Path to question list (EIP_test.json or similar JSON/JSONL).",
    )
    parser.add_argument(
        "--results-dir", "-r",
        required=True,
        help="Directory containing per-model result JSON files (e.g. EIP_<model>.json).",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output path for response matrix JSONL.",
    )
    parser.add_argument(
        "--id-key",
        default="q_id",
        help="Key in question items for question id (default: q_id).",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    q_id_to_index = {}
    for i, item in enumerate(questions):
        qid = item.get(args.id_key, item.get("q_id", i))
        q_id_to_index[int(qid)] = i

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    model_names = []
    matrix = [{} for _ in range(len(questions))]
    for i, q in enumerate(questions):
        matrix[i]["metabench_id"] = i
        matrix[i]["original_benchmark"] = q.get("dataset", "")
        matrix[i]["original_id"] = q.get("original_id", q.get(args.id_key, q.get("q_id", i)))

    for path in sorted(results_dir.iterdir()):
        if path.suffix.lower() != ".json" or path.name.startswith("."):
            continue
        model_name = model_name_from_filename(path.name)
        rows = load_result_file(path)
        for item in rows:
            qid = q_id_from_result(item)
            if qid is None:
                continue
            idx = q_id_to_index.get(qid)
            if idx is None:
                continue
            matrix[idx][model_name] = correct_from_result(item)
        model_names.append(model_name)

    for row in matrix:
        for m in model_names:
            if m not in row:
                row[m] = 0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in matrix:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(matrix)} rows, {len(model_names)} models to {out_path}")


if __name__ == "__main__":
    main()
