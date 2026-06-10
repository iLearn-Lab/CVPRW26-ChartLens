#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parallel repair low OCR-exact-copy-coverage chart summaries.

This script is a parallel version of repair_summary.py:
- It reads low_text_below_80.txt for real/synthetic.
- It reads image_metrics.jsonl as OCR reference.
- It reads the original chart2summary_predictions.jsonl.
- It sends image + OCR reference + original summary to a vision model.
- It repairs only low-coverage summaries.
- It writes one JSONL per worker shard to avoid concurrent-write corruption.
- It merges shard outputs into:
  output_root/{split}/repaired_low/chart2summary_predictions.jsonl
  output_root/{split}/merged/chart2summary_predictions.jsonl

Recommended:
  export AIGCBEST_API_KEY='your-key'
  python repair_summary_parallel.py --split all --workers 20 --sleep 0.2

Notes:
- Parallel API calls can trigger rate limits. If you see many 429/timeout errors,
  reduce --workers to 5 or 10, or increase --sleep.
- Cost does not decrease with parallelism. It only reduces wall-clock time.
"""

import os
import re
import json
import time
import base64
import argparse
import mimetypes
import multiprocessing as mp
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

from openai import OpenAI


# =========================
# 1. Default paths
# =========================

REAL_IMAGE_DIR = "/data2/caoruping/DataMFM/data/real/images"
SYNTHETIC_IMAGE_DIR = "/data2/caoruping/DataMFM/data/synthetic/images"

REAL_SUMMARY_PATH = "/data2/caoruping/DataMFM/challenge/baseline/real/chart2summary_predictions.jsonl"
SYNTHETIC_SUMMARY_PATH = "/data2/caoruping/DataMFM/challenge/baseline/synthetic/chart2summary_predictions.jsonl"

OCR_EVAL_ROOT = "/data2/caoruping/DataMFM/challenge/ocr_text_copy_coverage"
OUTPUT_ROOT = "/data2/caoruping/DataMFM/challenge/best/summary_textcopy_repaired_parallel"

DEFAULT_BASE_URL = "your_base_url"
DEFAULT_MODEL = "gpt-5.5"
MAX_RETRIES = 3


# =========================
# 2. Basic utilities
# =========================

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"JSONL not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                print(f"[WARN] invalid json at {path}:{line_no}: {repr(e)}", flush=True)
    return rows


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_summary_map(summary_path: Path) -> Dict[str, str]:
    mp: Dict[str, str] = {}
    for obj in read_jsonl(summary_path):
        imagename = obj.get("imagename")
        summary = obj.get("predicted_summary") or obj.get("summary") or ""
        if imagename:
            mp[imagename] = str(summary).strip()
    return mp


def load_original_rows(summary_path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(summary_path)
    order: List[str] = []
    latest: Dict[str, Dict[str, str]] = {}

    for obj in rows:
        imagename = obj.get("imagename")
        if not imagename:
            continue
        if imagename not in latest:
            order.append(imagename)
        latest[imagename] = {
            "imagename": imagename,
            "predicted_summary": str(obj.get("predicted_summary") or obj.get("summary") or "").strip(),
        }

    return [latest[name] for name in order]


def load_low_names(low_txt_path: Path) -> List[str]:
    if not low_txt_path.exists():
        raise FileNotFoundError(f"low txt not found: {low_txt_path}")

    names: List[str] = []
    with low_txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)

    seen = set()
    out: List[str] = []
    for x in names:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def load_metrics_map(metrics_path: Path) -> Dict[str, Dict[str, Any]]:
    mp: Dict[str, Dict[str, Any]] = {}
    if not metrics_path.exists():
        print(f"[WARN] metrics not found: {metrics_path}", flush=True)
        return mp

    with metrics_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                print(f"[WARN] invalid metrics json at {metrics_path}:{line_no}", flush=True)
                continue

            imagename = obj.get("imagename")
            if imagename:
                mp[imagename] = obj

    return mp


def load_done_from_files(paths: List[Path]) -> set:
    done = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("imagename") and obj.get("predicted_summary"):
                    done.add(obj["imagename"])
    return done


def resolve_image_path(image_dir: Path, imagename: str) -> Path:
    p = image_dir / imagename
    if p.exists():
        return p

    stem = Path(imagename).stem
    for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
        q = image_dir / f"{stem}{ext}"
        if q.exists():
            return q

    matches = list(image_dir.glob(f"{stem}.*"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Image not found: {image_dir}/{imagename}")


def encode_image(image_path: Path) -> str:
    with image_path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_mime_type(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if mime_type:
        return mime_type

    suffix = image_path.suffix.lower()
    if suffix in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    if text is None:
        return None

    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None

    return None


def normalize_summary_one_line(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def compact_list(xs: Any, max_items: int = 80, max_chars_each: int = 180) -> List[str]:
    if not isinstance(xs, list):
        return []

    out: List[str] = []
    seen = set()

    for x in xs:
        x = str(x).strip()
        if not x:
            continue
        x = re.sub(r"\s+", " ", x)
        if len(x) > max_chars_each:
            x = x[:max_chars_each].rstrip() + "..."
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
        if len(out) >= max_items:
            break

    return out


def format_ocr_reference(metrics: Dict[str, Any], max_ocr_items: int) -> str:
    if not metrics:
        return "No OCR metric record is available."

    text_char = metrics.get("text_char_recall")
    text_unit = metrics.get("text_unit_recall")
    num_recall = metrics.get("numeric_token_recall")

    unmatched_text = compact_list(metrics.get("unmatched_text", []), max_items=max_ocr_items)
    matched_text = compact_list(metrics.get("matched_text", []), max_items=max_ocr_items)
    unmatched_numbers = compact_list(metrics.get("unmatched_numbers", []), max_items=80)
    matched_numbers = compact_list(metrics.get("matched_numbers", []), max_items=80)

    def pct(x: Any) -> str:
        if x is None:
            return "NA"
        try:
            return f"{float(x) * 100:.2f}%"
        except Exception:
            return "NA"

    ref = {
        "previous_text_char_recall": pct(text_char),
        "previous_text_unit_recall": pct(text_unit),
        "previous_numeric_token_recall": pct(num_recall),
        "ocr_text_not_exactly_found_in_original_summary": unmatched_text,
        "ocr_text_already_exactly_found_in_original_summary": matched_text,
        "ocr_numbers_not_found_in_original_summary": unmatched_numbers,
        "ocr_numbers_already_found_in_original_summary": matched_numbers,
    }

    return json.dumps(ref, ensure_ascii=False, indent=2)


# =========================
# 3. Prompt
# =========================

def build_repair_prompt(split_name: str, imagename: str, original_summary: str, ocr_reference: str) -> str:
    if split_name == "real":
        style_hint = """
Style target for real charts:
- Keep the original summary's general real-chart style.
- It is okay to start with "This image is a [chart type] depicting ..." if that is already the style.
- Mention the exact visible title, subtitle, source, note, and publisher when visible.
- Preserve a concise but complete one-paragraph summary.
""".strip()
    else:
        style_hint = """
Style target for synthetic charts:
- Keep the original summary's general synthetic-chart style.
- It is okay to start with "The chart image is a [chart type] titled ..." if that is already the style.
- Mention the exact visible title, axis labels, legend labels, category labels, and annotations when visible.
- Preserve a clear one-paragraph summary.
""".strip()

    return f"""
You are repairing a chart summary for a Chart Understanding benchmark.

Important context:
- You are given the chart image.
- You are given the original predicted summary.
- You are also given OCR text extracted from the image. The OCR may contain errors and is only a reference.
- Your goal is to improve exact textual faithfulness to the chart while changing the original summary as little as possible.

Image filename:
{imagename}

Split:
{split_name}

OCR reference:
```json
{ocr_reference}
```

Original summary:
```text
{original_summary}
```

Repair rules:
1. Make the smallest possible edits to the original summary.
2. Preserve the original sentence order, paragraph structure, chart type, main trend descriptions, and numeric content unless the image clearly shows they are wrong.
3. If the chart contains visible original text such as title, subtitle, axis label, legend label, category label, source, note, or publisher, use the exact wording from the chart.
4. Do NOT replace chart text with synonyms or expanded paraphrases when the original chart wording is visible.
   - For example, if the chart says "Dept. of Justice", use "Dept. of Justice", not "Department of Justice".
   - If the chart says "PEW RESEARCH CENTER", use "PEW RESEARCH CENTER" when mentioning the publisher.
   - If the chart says "Source: ...", preserve the source wording as exactly as possible.
5. OCR may be wrong. Trust the image over OCR.
6. Do not add invisible facts, invisible labels, or unsupported numeric values.
7. Do not rewrite the whole summary unnecessarily.
8. Return only one valid JSON object with exactly this schema:
{{"summary": "..."}}

{style_hint}

Final output requirements:
- The summary must be a single paragraph string.
- No Markdown.
- No code fence.
- No explanation outside JSON.
""".strip()


# =========================
# 4. API call
# =========================

def make_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def call_vision_api(client: OpenAI, model: str, prompt: str, image_path: Path, temperature: float, max_retries: int) -> str:
    base64_image = encode_image(image_path)
    mime_type = get_image_mime_type(image_path)

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{base64_image}"
                                },
                            },
                        ],
                    }
                ],
                temperature=temperature,
            )

            content = response.choices[0].message.content
            if content is None:
                raise RuntimeError("Empty response content.")
            return content.strip()

        except Exception as e:
            last_error = e
            wait_time = min(2 ** attempt, 60)
            print(f"[WARN] API failed attempt={attempt}/{max_retries}: {repr(e)}", flush=True)
            print(f"[WARN] sleep {wait_time}s", flush=True)
            time.sleep(wait_time)

    raise RuntimeError(f"API failed after {max_retries} retries. Last error: {repr(last_error)}")


def repair_one_summary(
    client: OpenAI,
    model: str,
    image_path: Path,
    split_name: str,
    imagename: str,
    original_summary: str,
    metrics: Dict[str, Any],
    temperature: float,
    max_retries: int,
    max_ocr_items: int,
) -> str:
    ocr_reference = format_ocr_reference(metrics, max_ocr_items=max_ocr_items)
    prompt = build_repair_prompt(
        split_name=split_name,
        imagename=imagename,
        original_summary=original_summary,
        ocr_reference=ocr_reference,
    )

    raw = call_vision_api(
        client=client,
        model=model,
        prompt=prompt,
        image_path=image_path,
        temperature=temperature,
        max_retries=max_retries,
    )

    data = extract_json_from_text(raw)
    if not isinstance(data, dict) or "summary" not in data:
        raise ValueError(f"Model output is not valid summary JSON: {raw[:1000]}")

    summary = normalize_summary_one_line(data["summary"])
    if not summary:
        raise ValueError("Empty repaired summary.")

    return summary


# =========================
# 5. Split paths and merge
# =========================

def get_split_paths(split_name: str, args) -> Dict[str, Path]:
    if split_name == "real":
        return {
            "image_dir": Path(args.real_image_dir),
            "summary_path": Path(args.real_summary_path),
            "low_txt": Path(args.ocr_eval_root) / "real" / "low_text_below_80.txt",
            "metrics": Path(args.ocr_eval_root) / "real" / "image_metrics.jsonl",
            "out_dir": Path(args.output_root) / "real",
        }

    if split_name == "synthetic":
        return {
            "image_dir": Path(args.synthetic_image_dir),
            "summary_path": Path(args.synthetic_summary_path),
            "low_txt": Path(args.ocr_eval_root) / "synthetic" / "low_text_below_80.txt",
            "metrics": Path(args.ocr_eval_root) / "synthetic" / "image_metrics.jsonl",
            "out_dir": Path(args.output_root) / "synthetic",
        }

    raise ValueError(f"Unknown split: {split_name}")


def merge_repaired_with_original(split_name: str, original_summary_path: Path, shard_dir: Path, merged_path: Path, final_low_path: Path) -> None:
    original_rows = load_original_rows(original_summary_path)

    shard_files = sorted(shard_dir.glob("shard_*.jsonl"))
    repaired_map: Dict[str, str] = {}
    repaired_count = 0

    final_low_path.parent.mkdir(parents=True, exist_ok=True)
    with final_low_path.open("w", encoding="utf-8") as fout:
        for shard_file in shard_files:
            for obj in read_jsonl(shard_file):
                imagename = obj.get("imagename")
                summary = obj.get("predicted_summary")
                if not imagename or not summary:
                    continue
                repaired_count += 1
                repaired_map[imagename] = normalize_summary_one_line(summary)
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    merged: List[Dict[str, str]] = []
    replaced = 0

    for obj in original_rows:
        imagename = obj["imagename"]
        if imagename in repaired_map:
            merged.append({"imagename": imagename, "predicted_summary": repaired_map[imagename]})
            replaced += 1
        else:
            merged.append({"imagename": imagename, "predicted_summary": normalize_summary_one_line(obj["predicted_summary"])})

    write_jsonl(merged_path, merged)

    print(f"\n[MERGE] split={split_name}", flush=True)
    print(f"  original rows     = {len(original_rows)}", flush=True)
    print(f"  shard files       = {len(shard_files)}", flush=True)
    print(f"  repaired rows raw = {repaired_count}", flush=True)
    print(f"  repaired unique   = {len(repaired_map)}", flush=True)
    print(f"  replaced          = {replaced}", flush=True)
    print(f"  final low output  = {final_low_path}", flush=True)
    print(f"  merged output     = {merged_path}", flush=True)


# =========================
# 6. Worker
# =========================

def worker_main(worker_arg: Dict[str, Any]) -> Dict[str, Any]:
    split_name = worker_arg["split_name"]
    shard_id = worker_arg["shard_id"]
    total_shards = worker_arg["total_shards"]
    tasks = worker_arg["tasks"]

    image_dir = Path(worker_arg["image_dir"])
    shard_out = Path(worker_arg["shard_out"])
    shard_err = Path(worker_arg["shard_err"])

    model = worker_arg["model"]
    base_url = worker_arg["base_url"]
    api_key = worker_arg["api_key"]
    temperature = worker_arg["temperature"]
    max_retries = worker_arg["max_retries"]
    max_ocr_items = worker_arg["max_ocr_items"]
    sleep = worker_arg["sleep"]
    resume = worker_arg["resume"]

    client = make_client(api_key=api_key, base_url=base_url)

    done = load_done_from_files([shard_out]) if resume else set()
    if not resume:
        if shard_out.exists():
            shard_out.unlink()
        if shard_err.exists():
            shard_err.unlink()

    ok = 0
    err = 0
    skipped = 0

    print(f"[WORKER {shard_id}/{total_shards}] start tasks={len(tasks)}, already_done={len(done)}", flush=True)

    for local_idx, task in enumerate(tasks, 1):
        imagename = task["imagename"]

        if resume and imagename in done:
            skipped += 1
            continue

        try:
            image_path = resolve_image_path(image_dir, imagename)
            repaired_summary = repair_one_summary(
                client=client,
                model=model,
                image_path=image_path,
                split_name=split_name,
                imagename=imagename,
                original_summary=task["original_summary"],
                metrics=task.get("metrics", {}),
                temperature=temperature,
                max_retries=max_retries,
                max_ocr_items=max_ocr_items,
            )

            out_obj = {
                "imagename": imagename,
                "predicted_summary": repaired_summary,
                "original_summary": task["original_summary"],
                "repair_source": "parallel_image+ocr_reference+original_summary",
                "previous_text_char_recall": task.get("metrics", {}).get("text_char_recall"),
                "previous_text_unit_recall": task.get("metrics", {}).get("text_unit_recall"),
                "previous_numeric_token_recall": task.get("metrics", {}).get("numeric_token_recall"),
                "shard_id": shard_id,
            }

            append_jsonl(shard_out, out_obj)
            done.add(imagename)
            ok += 1

            if ok % 10 == 0:
                print(f"[WORKER {shard_id}] ok={ok}, err={err}, skipped={skipped}, progress={local_idx}/{len(tasks)}", flush=True)

        except Exception as e:
            err_obj = {
                "imagename": imagename,
                "error": repr(e),
                "shard_id": shard_id,
            }
            append_jsonl(shard_err, err_obj)
            err += 1
            print(f"[WORKER {shard_id}] ERROR {imagename}: {repr(e)}", flush=True)

        if sleep > 0:
            time.sleep(sleep)

    print(f"[WORKER {shard_id}] done ok={ok}, err={err}, skipped={skipped}", flush=True)

    return {
        "split": split_name,
        "shard_id": shard_id,
        "ok": ok,
        "err": err,
        "skipped": skipped,
    }


def build_tasks_for_split(split_name: str, args) -> Tuple[Dict[str, Path], List[Dict[str, Any]]]:
    paths = get_split_paths(split_name, args)

    low_names = load_low_names(paths["low_txt"])
    if args.limit is not None:
        low_names = low_names[: args.limit]

    summary_map = load_summary_map(paths["summary_path"])
    metrics_map = load_metrics_map(paths["metrics"])

    tasks: List[Dict[str, Any]] = []
    missing_summary = 0

    for imagename in low_names:
        original_summary = summary_map.get(imagename)
        if not original_summary:
            missing_summary += 1
            continue

        tasks.append({
            "imagename": imagename,
            "original_summary": original_summary,
            "metrics": metrics_map.get(imagename, {}),
        })

    if missing_summary:
        print(f"[WARN] split={split_name}, missing_summary={missing_summary}", flush=True)

    return paths, tasks


def process_split_parallel(split_name: str, args) -> None:
    paths, all_tasks = build_tasks_for_split(split_name, args)

    out_dir = paths["out_dir"]
    shard_dir = out_dir / "repaired_low_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    final_low_path = out_dir / "repaired_low" / "chart2summary_predictions.jsonl"
    merged_path = out_dir / "merged" / "chart2summary_predictions.jsonl"

    print("=" * 100, flush=True)
    print(f"[SPLIT]    {split_name}", flush=True)
    print(f"[TASKS]    {len(all_tasks)}", flush=True)
    print(f"[WORKERS]  {args.workers}", flush=True)
    print(f"[IMAGE_DIR] {paths['image_dir']}", flush=True)
    print(f"[SUMMARY]   {paths['summary_path']}", flush=True)
    print(f"[SHARD_DIR] {shard_dir}", flush=True)
    print(f"[FINAL_LOW] {final_low_path}", flush=True)
    print(f"[MERGED]    {merged_path}", flush=True)
    print("=" * 100, flush=True)

    if args.dry_run:
        print("[DRY_RUN] first tasks:", [t["imagename"] for t in all_tasks[:10]], flush=True)
        return

    # Stable shard assignment by original low_txt order.
    shard_tasks: List[List[Dict[str, Any]]] = [[] for _ in range(args.workers)]
    for idx, task in enumerate(all_tasks):
        shard_tasks[idx % args.workers].append(task)

    api_key = args.api_key or os.environ.get("AIGCBEST_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("API key is missing. Set AIGCBEST_API_KEY or OPENAI_API_KEY, or pass --api_key.")

    worker_args: List[Dict[str, Any]] = []
    for shard_id in range(args.workers):
        worker_args.append({
            "split_name": split_name,
            "shard_id": shard_id,
            "total_shards": args.workers,
            "tasks": shard_tasks[shard_id],
            "image_dir": str(paths["image_dir"]),
            "shard_out": str(shard_dir / f"shard_{shard_id:03d}.jsonl"),
            "shard_err": str(shard_dir / f"shard_{shard_id:03d}.errors.jsonl"),
            "model": args.model,
            "base_url": args.base_url,
            "api_key": api_key,
            "temperature": args.temperature,
            "max_retries": args.max_retries,
            "max_ocr_items": args.max_ocr_items,
            "sleep": args.sleep,
            "resume": args.resume,
        })

    # Use spawn for safer OpenAI client / multiprocessing behavior.
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        results = pool.map(worker_main, worker_args)

    print(f"\n[WORKER RESULTS] split={split_name}", flush=True)
    for r in results:
        print(r, flush=True)

    merge_repaired_with_original(
        split_name=split_name,
        original_summary_path=paths["summary_path"],
        shard_dir=shard_dir,
        merged_path=merged_path,
        final_low_path=final_low_path,
    )


# =========================
# 7. CLI
# =========================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--split", choices=["real", "synthetic", "all"], default="all")
    parser.add_argument("--workers", type=int, default=20)

    parser.add_argument("--real_image_dir", default=REAL_IMAGE_DIR)
    parser.add_argument("--synthetic_image_dir", default=SYNTHETIC_IMAGE_DIR)

    parser.add_argument("--real_summary_path", default=REAL_SUMMARY_PATH)
    parser.add_argument("--synthetic_summary_path", default=SYNTHETIC_SUMMARY_PATH)

    parser.add_argument("--ocr_eval_root", default=OCR_EVAL_ROOT)
    parser.add_argument("--output_root", default=OUTPUT_ROOT)

    parser.add_argument("--base_url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--max_retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--max_ocr_items", type=int, default=80)

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    args.resume = not args.no_resume

    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    print(f"[INFO] model       = {args.model}", flush=True)
    print(f"[INFO] base_url    = {args.base_url}", flush=True)
    print(f"[INFO] split       = {args.split}", flush=True)
    print(f"[INFO] workers     = {args.workers}", flush=True)
    print(f"[INFO] output_root = {args.output_root}", flush=True)
    print(f"[INFO] resume      = {args.resume}", flush=True)
    print(f"[INFO] dry_run     = {args.dry_run}", flush=True)

    if args.split == "all":
        splits = ["real", "synthetic"]
    else:
        splits = [args.split]

    for split_name in splits:
        process_split_parallel(split_name, args)

    print("\n[DONE]", flush=True)


if __name__ == "__main__":
    main()
