#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Use a vision-capable AI model as a judge/calibrator for Chart2CSV + Chart2Summary baseline outputs.

Input:
  baseline/{split}/chart2csv_predictions.jsonl
  baseline/{split}/chart2summary_predictions.jsonl
  data/{split}/images/*.png

Output:
  output/{split}/chart2csv_predictions.jsonl          # final csv: original if pass, corrected if fail
  output/{split}/chart2summary_predictions.jsonl      # final summary: original if pass, corrected if fail
  output/{split}/calibration_audit.jsonl              # status / score / reasons / corrections

Example:
  export OPENAI_API_KEY="your_key"
  python calibrate_baseline_with_ai.py \
    --split real \
    --baseline_root /data2/caoruping/DataMFM/data/api/baseline \
    --image_root /data2/caoruping/DataMFM/data \
    --output_root /data2/caoruping/DataMFM/data/api/result/gemini_calibrator \
    --base_url "your_base_url" \
    --model gemini-3.5-flash \
    --threshold 85 \
    --sleep 1
"""

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple



IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# -------------------------
# IO helpers
# -------------------------

def read_jsonl_map(jsonl_path: Path, value_field: str) -> Dict[str, str]:
    """Read a jsonl file into {imagename: value_field}. If duplicated, keep the last non-empty value."""
    result: Dict[str, str] = {}
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                print(f"[WARN] Skip invalid JSON at {jsonl_path}:{line_no}: {repr(e)}", file=sys.stderr)
                continue

            imagename = str(obj.get("imagename", "")).strip()
            value = obj.get(value_field, None)
            if not imagename or value is None:
                continue

            value = str(value).strip()
            if value:
                result[imagename] = value

    return result


def load_done_imagenames(audit_path: Path) -> set:
    """Resume by audit file: if a sample already has a status, skip it."""
    done = set()
    if not audit_path.exists():
        return done
    with audit_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            imagename = obj.get("imagename")
            if imagename and obj.get("status") in {"PASS", "FAIL", "ERROR"}:
                done.add(imagename)
    return done


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def unlink_if_exists(paths: Iterable[Path]) -> None:
    for p in paths:
        if p.exists():
            p.unlink()


# -------------------------
# Image + model helpers
# -------------------------

def get_image_mime_type(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if mime_type:
        return mime_type
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


def encode_image_to_data_url(image_path: Path) -> str:
    mime_type = get_image_mime_type(image_path)
    with image_path.open("rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from raw model output. Supports pure JSON, fenced JSON, or text around JSON."""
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

    # Greedy first/last braces is usually better for nested JSON than a non-greedy regex.
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            return None
    return None


def call_vision_api(
    client: Any,
    model: str,
    prompt: str,
    image_path: Path,
    temperature: float,
    max_retries: int,
    max_tokens: Optional[int] = None,
) -> str:
    data_url = encode_image_to_data_url(image_path)
    last_error: Optional[BaseException] = None

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": temperature,
    }
    if max_tokens is not None and max_tokens > 0:
        kwargs["max_tokens"] = max_tokens

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if content is None:
                raise RuntimeError("Empty response content.")
            return str(content).strip()
        except Exception as e:
            last_error = e
            wait_seconds = min(2 ** attempt, 60)
            print(f"[WARN] API failed attempt={attempt}/{max_retries}: {repr(e)}")
            print(f"[WARN] sleep {wait_seconds}s then retry")
            time.sleep(wait_seconds)

    raise RuntimeError(f"API call failed after {max_retries} retries. Last error: {repr(last_error)}")


# -------------------------
# Prompt
# -------------------------

def build_judge_calibrate_prompt(
    split: str,
    imagename: str,
    baseline_csv: str,
    baseline_summary: str,
    threshold: int,
) -> str:
    """
    One-pass judge + calibrate.
    Key idea: do NOT regenerate if baseline is already good. Only correct factual/numeric/table errors.
    """
    style_hint = """
For real charts, keep the original summary style as much as possible. It often starts with "This image is ..." and may mention title, axes, source, publisher, layout, trends, and notable numeric values.
""" if split == "real" else """
For synthetic charts, keep the original summary style as much as possible. It often starts with "The chart image is ..." and may mention title, visual encoding, colors, labels, values, and concise visual interpretation.
"""

    return f"""
You are a strict chart benchmark judge and calibrator.

You will receive:
1. One chart image.
2. A baseline CSV extracted from the image.
3. A baseline summary written from that CSV/image.

Your job is NOT to freely rewrite everything. Your job is to judge and minimally calibrate.

Evaluation criteria, total 100:
- CSV numeric correctness: whether values match printed labels or visual scale.
- CSV structural quality: whether rows/columns/categories/series match the chart.
- Summary numeric-fact correctness: whether every mentioned value is supported by the chart and CSV.
- Summary-CSV consistency: whether summary facts correspond to table values.
- Minor wording/style is not important. Do not penalize style unless it causes factual ambiguity.

Pass rule:
- If overall quality_score >= {threshold}, return status "PASS".
- If overall quality_score < {threshold}, return status "FAIL" and provide corrected_csv and corrected_summary.

Correction rules when FAIL:
- Correct wrong numeric values, missing obvious categories/series, swapped labels, malformed CSV structure, and summary facts inconsistent with the chart.
- Keep the original summary's sentence style and wording as much as possible.
- Only change numbers, labels, table structure, or factual claims that are wrong.
- If the CSV is wrong and the summary mentions those wrong numbers, correct both together.
- Use plain numeric cells in CSV. Do not put %, $, commas, or units inside numeric cells unless they are unavoidable labels.
- Put units in column names when needed.
- The CSV must have a header row.
- The summary must be one paragraph.

Correction rules when PASS:
- corrected_csv must be an empty string.
- corrected_summary must be an empty string.
- Do not rewrite a qualified sample.

Important:
- Judge against the IMAGE first. Use the CSV only as candidate data.
- If exact values are printed, use printed values.
- If values are not printed, estimate carefully from the axis scale.
- Do not invent invisible categories, sources, publishers, notes, or values.
- Do not add Markdown, code fences, or explanations outside JSON.
{style_hint}

Return exactly one valid JSON object with these keys:
{{
  "status": "PASS" or "FAIL",
  "quality_score": integer from 0 to 100,
  "csv_judgement": "brief English judgement of CSV quality",
  "summary_judgement": "brief English judgement of summary quality",
  "corrected_csv": "CSV text if FAIL, otherwise empty string",
  "corrected_summary": "one-paragraph summary if FAIL, otherwise empty string"
}}

Current split: {split}
Image filename: {imagename}

Baseline CSV:
{baseline_csv}

Baseline summary:
{baseline_summary}
""".strip()


def normalize_result(
    result: Dict[str, Any],
    baseline_csv: str,
    baseline_summary: str,
    threshold: int,
) -> Dict[str, Any]:
    """Normalize model JSON and make it safe for downstream output."""
    status = str(result.get("status", "")).strip()
    try:
        score = int(round(float(result.get("quality_score", 0))))
    except Exception:
        score = 0
    score = max(0, min(100, score))

    # If model gives inconsistent status/score, let score decide.
    if score >= threshold:
        status = "PASS"
    else:
        status = "FAIL"

    corrected_csv = str(result.get("corrected_csv", "") or "").strip()
    corrected_summary = str(result.get("corrected_summary", "") or "").strip()
    corrected_summary = re.sub(r"\s+", " ", corrected_summary).strip()

    if status == "PASS":
        corrected_csv = ""
        corrected_summary = ""
        final_csv = baseline_csv
        final_summary = re.sub(r"\s+", " ", baseline_summary).strip()
    else:
        # Fallback: if a bad response forgot a correction, keep the original rather than output empty.
        final_csv = corrected_csv if corrected_csv else baseline_csv
        final_summary = corrected_summary if corrected_summary else re.sub(r"\s+", " ", baseline_summary).strip()

    return {
        "status": status,
        "quality_score": score,
        "csv_judgement": str(result.get("csv_judgement", "") or "").strip(),
        "summary_judgement": str(result.get("summary_judgement", "") or "").strip(),
        "corrected_csv": corrected_csv,
        "corrected_summary": corrected_summary,
        "final_csv": final_csv,
        "final_summary": final_summary,
    }


def judge_and_calibrate_one(
    client: Any,
    model: str,
    split: str,
    imagename: str,
    image_path: Path,
    baseline_csv: str,
    baseline_summary: str,
    threshold: int,
    temperature: float,
    max_retries: int,
    max_tokens: Optional[int],
) -> Tuple[Dict[str, Any], str]:
    prompt = build_judge_calibrate_prompt(
        split=split,
        imagename=imagename,
        baseline_csv=baseline_csv,
        baseline_summary=baseline_summary,
        threshold=threshold,
    )
    raw = call_vision_api(
        client=client,
        model=model,
        prompt=prompt,
        image_path=image_path,
        temperature=temperature,
        max_retries=max_retries,
        max_tokens=max_tokens,
    )
    data = extract_json_from_text(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Model output is not valid JSON. Raw head: {raw[:500]}")
    return normalize_result(data, baseline_csv, baseline_summary, threshold), raw


# -------------------------
# Main process
# -------------------------

def find_image(image_dir: Path, imagename: str) -> Optional[Path]:
    p = image_dir / imagename
    if p.exists():
        return p

    stem = Path(imagename).stem
    for ext in IMAGE_EXTS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def process_split(args: argparse.Namespace, split: str, client: Any) -> None:
    baseline_dir = Path(args.baseline_root) / split
    image_dir = Path(args.image_root) / split / "images"
    output_dir = Path(args.output_root) / split

    csv_in = baseline_dir / "chart2csv_predictions.jsonl"
    summary_in = baseline_dir / "chart2summary_predictions.jsonl"

    csv_out = output_dir / "chart2csv_predictions.jsonl"
    summary_out = output_dir / "chart2summary_predictions.jsonl"
    audit_out = output_dir / "calibration_audit.jsonl"
    raw_out = output_dir / "raw_model_outputs.jsonl"

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    baseline_csv_map = read_jsonl_map(csv_in, "predicted_csv")
    baseline_summary_map = read_jsonl_map(summary_in, "predicted_summary")
    imagenames = sorted(set(baseline_csv_map.keys()) | set(baseline_summary_map.keys()))
    if args.limit is not None:
        imagenames = imagenames[: args.limit]

    if not args.resume:
        unlink_if_exists([csv_out, summary_out, audit_out, raw_out])
        done = set()
    else:
        done = load_done_imagenames(audit_out)

    print("=" * 90)
    print(f"[INFO] split: {split}")
    print(f"[INFO] baseline csv: {csv_in} ({len(baseline_csv_map)} rows)")
    print(f"[INFO] baseline summary: {summary_in} ({len(baseline_summary_map)} rows)")
    print(f"[INFO] image dir: {image_dir}")
    print(f"[INFO] output dir: {output_dir}")
    print(f"[INFO] total samples to consider: {len(imagenames)}")
    print(f"[INFO] resume: {args.resume}, already done: {len(done)}")
    print("=" * 90)

    n_pass = 0
    n_fail = 0
    n_error = 0

    for idx, imagename in enumerate(imagenames, start=1):
        if imagename in done:
            print(f"[{split}] [{idx}/{len(imagenames)}] SKIP done: {imagename}")
            continue

        baseline_csv = baseline_csv_map.get(imagename, "").strip()
        baseline_summary = baseline_summary_map.get(imagename, "").strip()
        image_path = find_image(image_dir, imagename)

        print(f"\n[{split}] [{idx}/{len(imagenames)}] {imagename}")

        if image_path is None:
            n_error += 1
            err_obj = {
                "imagename": imagename,
                "status": "ERROR",
                "error": f"Image not found in {image_dir}",
                "baseline_csv_empty": not bool(baseline_csv),
                "baseline_summary_empty": not bool(baseline_summary),
            }
            append_jsonl(audit_out, err_obj)
            print(f"[ERROR] image not found: {imagename}")
            continue

        try:
            result, raw = judge_and_calibrate_one(
                client=client,
                model=args.model,
                split=split,
                imagename=imagename,
                image_path=image_path,
                baseline_csv=baseline_csv,
                baseline_summary=baseline_summary,
                threshold=args.threshold,
                temperature=args.temperature,
                max_retries=args.max_retries,
                max_tokens=args.max_tokens,
            )

            status = result["status"]
            if status == "PASS":
                n_pass += 1
            else:
                n_fail += 1

            append_jsonl(csv_out, {"imagename": imagename, "predicted_csv": result["final_csv"]})
            append_jsonl(summary_out, {"imagename": imagename, "predicted_summary": result["final_summary"]})

            audit_obj = {
                "imagename": imagename,
                "status": status,
                "quality_score": result["quality_score"],
                "csv_judgement": result["csv_judgement"],
                "summary_judgement": result["summary_judgement"],
                "used_correction": status == "FAIL",
                "corrected_csv": result["corrected_csv"],
                "corrected_summary": result["corrected_summary"],
            }
            append_jsonl(audit_out, audit_obj)

            if args.save_raw:
                append_jsonl(raw_out, {"imagename": imagename, "raw": raw})

            print(f"[OK] status={status}, score={result['quality_score']}")
            if result["csv_judgement"]:
                print(f"[CSV] {result['csv_judgement'][:160]}")
            if result["summary_judgement"]:
                print(f"[SUM] {result['summary_judgement'][:160]}")

        except Exception as e:
            n_error += 1
            append_jsonl(
                audit_out,
                {
                    "imagename": imagename,
                    "status": "ERROR",
                    "error": repr(e),
                    "baseline_csv_empty": not bool(baseline_csv),
                    "baseline_summary_empty": not bool(baseline_summary),
                },
            )
            print(f"[ERROR] failed: {repr(e)}")

        if args.sleep > 0:
            time.sleep(args.sleep)

    print("\n" + "=" * 90)
    print(f"[DONE] split={split}, pass={n_pass}, fail_corrected={n_fail}, error={n_error}")
    print(f"[DONE] final csv: {csv_out}")
    print(f"[DONE] final summary: {summary_out}")
    print(f"[DONE] audit: {audit_out}")
    print("=" * 90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["real", "synthetic", "all"], required=True)
    parser.add_argument("--baseline_root", default="/data2/caoruping/DataMFM/data/api/baseline")
    parser.add_argument("--image_root", default="/data2/caoruping/DataMFM/data")
    parser.add_argument("--output_root", default="/data2/caoruping/DataMFM/data/api/result/gemini_calibrator")

    parser.add_argument("--base_url", default=os.environ.get("OPENAI_BASE_URL", "your_base_url"))
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--model", default="gemini-3.5-flash")

    parser.add_argument("--threshold", type=int, default=85)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--max_tokens", type=int, default=None, help="Optional output token limit. Leave unset for provider default.")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N samples for debugging.")
    parser.add_argument("--no_resume", action="store_true", help="Overwrite previous output and restart.")
    parser.add_argument("--save_raw", action="store_true", help="Save raw model outputs to raw_model_outputs.jsonl.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.resume = not args.no_resume

    if not args.api_key:
        raise RuntimeError("Missing API key. Set OPENAI_API_KEY or pass --api_key.")

    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("Missing dependency: pip install openai") from e

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    print(f"[INFO] model: {args.model}")
    print(f"[INFO] base_url: {args.base_url}")
    print(f"[INFO] threshold: {args.threshold}")

    splits = ["real", "synthetic"] if args.split == "all" else [args.split]
    for split in splits:
        process_split(args, split, client)


if __name__ == "__main__":
    main()
