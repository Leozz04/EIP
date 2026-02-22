#!/usr/bin/env python3
"""
Find pairs where the shorter question is labeled harder by humans.

Inputs:
- MetaBench_test.json: loaded via config.Servers.Server base path.
- A pairs file (TSV/CSV/JSONL) with columns: q1_id, q2_id, human
  where human=1 means q1 harder; human=2 means q2 harder; 0 ignored.

Length metric:
- Default uses character count of the question text.
- Optional: token count via tiktoken (cl100k_base) or whitespace split.

Significance rule (configurable):
- A question is "significantly shorter" if:
    shorter_len <= longer_len * ratio_threshold
  AND
    (longer_len - shorter_len) >= min_abs_diff
Defaults: ratio_threshold=0.7, min_abs_diff=30 tokens.

Outputs:
- By default writes:
  Experiments/ICLR2025/length_paradox_pairs.csv
  with columns:
    q1_id,q2_id,human,len1,len2,abs_diff,shorter,shorter_is_human_harder,ratio_ok,abs_ok,dataset1,dataset2
"""
import argparse
import csv
import json
import os
import sys
from typing import Dict, Tuple, Any, List, Callable

# Prefer repo utilities for path resolution and JSON reading
try:
    # Ensure repo root on sys.path when running as a script from a subdir
    _here = os.path.dirname(os.path.abspath(__file__))
    _probe = _here
    for _ in range(4):
        if os.path.exists(os.path.join(_probe, "setup.py")):
            if _probe not in sys.path:
                sys.path.insert(0, _probe)
            break
        _probe = os.path.dirname(_probe)
    from config.Servers import Server
    from config.utils import json_loader
except Exception as e:
    print("Failed to import repo utilities. Ensure you run within the Metabench repo.", file=sys.stderr)
    raise

def guess_question_text(item: Dict[str, Any]) -> str:
    """
    Try to standardize the "question text" across different datasets inside MetaBench.
    Primary key is 'question'; fallbacks handle variants seen in MetaBench.
    """
    # Primary
    if "question" in item and isinstance(item["question"], str):
        return item["question"]
    # Common fallbacks
    for key in ("text", "prompt", "instruction", "Problem", "Question"):
        if key in item and isinstance(item[key], str):
            return item[key]
    # HellaSwag-like entries (ctx + endings)
    ctx = item.get("ctx")
    if isinstance(ctx, str) and ctx.strip():
        endings = item.get("endings")
        if isinstance(endings, list):
            return ctx + " Options: " + " ".join(str(e) for e in endings)
        # Older split fields
        ctx_a = item.get("ctx_a", "")
        ctx_b = item.get("ctx_b", "")
        if ctx_a or ctx_b:
            return f"{ctx_a} {ctx_b}".strip()
        return ctx
    # Last resort: join any string-like fields
    parts = []
    for k, v in item.items():
        if isinstance(v, str) and k not in ("solution", "cot_content", "answer"):
            parts.append(v)
    return " ".join(parts) if parts else ""

def get_length_fn(metric: str = "chars", tokenizer_pref: str = "auto") -> Callable[[str], int]:
    """
    Return a callable that maps a string to a length.
    - metric == 'chars': character count (default).
    - metric == 'tokens': token count using tiktoken (if available) or whitespace split.
    """
    metric = (metric or "chars").lower()
    if metric == "chars":
        return lambda s: len(s or "")

    # tokens
    if tokenizer_pref not in ("auto", "tiktoken", "whitespace"):
        tokenizer_pref = "auto"
    if tokenizer_pref in ("auto", "tiktoken"):
        try:
            import tiktoken  # type: ignore
            enc = tiktoken.get_encoding("cl100k_base")
            return lambda s: len(enc.encode(s or ""))
        except Exception:
            if tokenizer_pref == "tiktoken":
                print("tiktoken requested but not available; falling back to whitespace.", file=sys.stderr)
    return lambda s: len((s or "").split())

def load_metabench_index() -> Dict[int, Dict[str, Any]]:
    """
    Load MetaBench_test.json and index by q_id.
    """
    base_path = Server().base_path
    meta_path = os.path.join(base_path, "Benchmark", "Metabench", "data", "MetaBench_test.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"MetaBench_test.json not found at {meta_path}")
    data = json_loader(meta_path)
    index = {}
    missing = 0
    for item in data:
        try:
            qid = int(item["q_id"])
            index[qid] = item
        except Exception:
            missing += 1
    if missing:
        print(f"Warning: {missing} items lacked usable q_id.", file=sys.stderr)
    return index

def read_pairs(path: str) -> List[Tuple[int, int, int]]:
    """
    Read pairs from TSV/CSV/JSONL.
    - TSV/CSV requires headers: q1_id, q2_id, human (case-insensitive match).
    - JSONL expects objects with those keys.
    """
    _, ext = os.path.splitext(path.lower())
    pairs: List[Tuple[int, int, int]] = []

    def norm_key(k: str) -> str:
        return k.strip().lower().replace("-", "_")

    if ext in (".tsv", ".csv"):
        with open(path, "r", newline="") as f:
            dialect = csv.excel_tab if ext == ".tsv" else csv.excel
            reader = csv.DictReader(f, dialect=dialect)
            # Normalize headers
            headers = {norm_key(h): h for h in reader.fieldnames or []}
            q1k = headers.get("q1_id")
            q2k = headers.get("q2_id")
            hk = headers.get("human")
            if not (q1k and q2k and hk):
                raise ValueError("Missing required columns q1_id,q2_id,human in header.")
            for row in reader:
                try:
                    q1 = int(str(row[q1k]).strip())
                    q2 = int(str(row[q2k]).strip())
                    h = int(str(row[hk]).strip())
                    pairs.append((q1, q2, h))
                except Exception:
                    continue
    else:
        # JSON or JSONL
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                q1 = int(obj.get("q1_id"))
                q2 = int(obj.get("q2_id"))
                h = int(obj.get("human"))
                pairs.append((q1, q2, h))
    return pairs

def analyze_pairs(
    pairs: List[Tuple[int, int, int]],
    index: Dict[int, Dict[str, Any]],
    len_fn,
    ratio_threshold: float,
    min_abs_diff: int
):
    """
    Compute lengths and filter paradox pairs.
    Returns:
      rows: all analyzed rows (dicts)
      paradox: filtered rows where shorter is human-harder under significance rule
    """
    rows = []
    paradox = []
    for q1, q2, human in pairs:
        if human not in (1, 2):
            # ignore ties/unknowns
            continue
        item1 = index.get(q1)
        item2 = index.get(q2)
        if item1 is None or item2 is None:
            rows.append({
                "q1_id": q1, "q2_id": q2, "human": human,
                "len1": None, "len2": None, "abs_diff": None,
                "shorter": None, "shorter_is_human_harder": None,
                "ratio_ok": None, "abs_ok": None,
                "dataset1": item1.get("dataset") if item1 else None,
                "dataset2": item2.get("dataset") if item2 else None,
            })
            continue
        qtext1 = guess_question_text(item1)
        qtext2 = guess_question_text(item2)
        l1 = len_fn(qtext1)
        l2 = len_fn(qtext2)
        abs_diff = abs(l1 - l2)
        shorter = 1 if l1 < l2 else (2 if l2 < l1 else 0)
        # Which one humans say harder?
        human_harder = human
        shorter_is_harder = (shorter == human_harder)
        # significance
        if l1 == l2:
            ratio_ok = False
        else:
            shorter_len = min(l1, l2)
            longer_len = max(l1, l2)
            ratio_ok = shorter_len <= longer_len * ratio_threshold
        abs_ok = abs_diff >= min_abs_diff

        row = {
            "q1_id": q1, "q2_id": q2, "human": human,
            "len1": l1, "len2": l2, "abs_diff": abs_diff,
            "shorter": shorter, "shorter_is_human_harder": shorter_is_harder,
            "ratio_ok": ratio_ok, "abs_ok": abs_ok,
            "dataset1": item1.get("dataset"), "dataset2": item2.get("dataset"),
        }
        rows.append(row)
        if shorter_is_harder and ratio_ok and abs_ok:
            paradox.append(row)
    return rows, paradox

def write_csv(path: str, rows: List[Dict[str, Any]]):
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    headers = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def main():
    parser = argparse.ArgumentParser(description="Find length paradox pairs from MetaBench.")
    parser.add_argument("--pairs", type=str, required=True,
                        help="Path to TSV/CSV/JSONL with columns q1_id,q2_id,human.")
    parser.add_argument("--metric", type=str, default="chars", choices=["chars", "tokens"],
                        help="Length metric: 'chars' (default) or 'tokens'.")
    parser.add_argument("--tokenizer", type=str, default="auto", choices=["auto", "tiktoken", "whitespace"],
                        help="Tokenizer when --metric tokens. Default: auto.")
    parser.add_argument("--ratio-threshold", type=float, default=0.7,
                        help="shorter_len <= longer_len * ratio_threshold (default 0.7)")
    parser.add_argument("--min-abs-diff", type=int, default=30,
                        help="Require at least this many tokens difference (default 30).")
    parser.add_argument("--out", type=str, default="Experiments/ICLR2025/length_paradox_pairs.csv",
                        help="Output CSV of all pairs with flags (default: Experiments/ICLR2025/length_paradox_pairs.csv)")
    parser.add_argument("--only-paradox", action="store_true",
                        help="If set, write only paradox rows to the output CSV.")
    args = parser.parse_args()

    len_fn = get_length_fn(args.metric, args.tokenizer)
    index = load_metabench_index()
    pairs = read_pairs(args.pairs)
    rows, paradox = analyze_pairs(
        pairs=pairs,
        index=index,
        len_fn=len_fn,
        ratio_threshold=args.ratio_threshold,
        min_abs_diff=args.min_abs_diff,
    )
    to_write = paradox if args.only_paradox else rows
    write_csv(args.out, to_write)

    print(f"Analyzed pairs: {len(rows)}")
    print(f"Paradox pairs (shorter labeled harder by human, significant by thresholds): {len(paradox)}")
    print(f"Wrote: {args.out}")

if __name__ == "__main__":
    main()
