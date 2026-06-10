#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_use_onednn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")

import argparse
import csv
import json
import re
import statistics
import unicodedata
from pathlib import Path

from tqdm import tqdm


NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z0-9])")


def normalize_text(s: str, mode: str = "relaxed") -> str:
    """
    strict:
      - lowercase
      - unicode normalize
      - collapse spaces
      - keep punctuation

    relaxed:
      - lowercase
      - unicode normalize
      - remove footnote marks
      - punctuation -> spaces
      - collapse spaces

    Note: relaxed mode still does not match "U.S." to "United States" or
    "S. Korea" to "South Korea".
    """
    if s is None:
        return ""

    s = unicodedata.normalize("NFKC", str(s))
    s = (
        s.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    s = s.lower()

    if mode == "relaxed":
        s = re.sub(r"[\*\^\u2020\u2021]+", " ", s)
        s = re.sub(r"[^\w]+", " ", s)

    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_number(s: str) -> str:
    s = str(s).strip()
    s = s.replace(",", "")
    if s.endswith("%"):
        s = s[:-1]
    return s


def extract_summary_numbers(summary: str):
    return set(normalize_number(x.group(0)) for x in NUM_TOKEN_RE.finditer(summary or ""))


def split_ocr_text_units(raw_text: str):
    """
    Split one OCR-recognized span into:
    - text_unit: text after removing standalone numeric tokens
    - number_units: standalone numeric tokens

    Examples:
      "Canada 67 31" -> text_unit = "Canada", number_units = ["67", "31"]
      "Source: Spring 2013 Global Attitudes Survey, Q26."
        -> text_unit = "Source: Spring Global Attitudes Survey, Q26.", number_units = ["2013"]
    """
    raw_text = str(raw_text).strip()
    if not raw_text:
        return [], []

    number_units = [m.group(0) for m in NUM_TOKEN_RE.finditer(raw_text)]

    text_part = NUM_TOKEN_RE.sub(" ", raw_text)
    text_part = re.sub(r"\s+", " ", text_part).strip()

    text_units = []
    if text_part and any(ch.isalpha() for ch in text_part):
        text_units.append(text_part)

    return text_units, number_units


def load_jsonl_summary(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] invalid json: {path}:{line_no}")
                continue

            imagename = (
                obj.get("imagename")
                or obj.get("image")
                or obj.get("filename")
                or obj.get("file_name")
            )
            summary = (
                obj.get("predicted_summary")
                or obj.get("summary")
                or obj.get("text")
                or ""
            )

            if not imagename:
                print(f"[WARN] missing imagename: {path}:{line_no}")
                continue

            records.append(
                {
                    "imagename": imagename,
                    "summary": summary,
                }
            )

    return records


def resolve_image_path(images_dir: Path, imagename: str):
    p = images_dir / imagename
    if p.exists():
        return p

    stem = Path(imagename).stem
    for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
        q = images_dir / f"{stem}{ext}"
        if q.exists():
            return q

    matches = list(images_dir.glob(f"{stem}.*"))
    if matches:
        return matches[0]

    return None


def make_paddle_ocr(lang: str = "en"):
    try:
        from paddleocr import PaddleOCR
    except Exception as e:
        raise RuntimeError(
            "Cannot import paddleocr. Install it first, for example: "
            "pip install paddleocr paddlepaddle"
        ) from e

    candidates = [
        # PaddleOCR 3.x: disable document orientation, unwarping, and textline orientation classifiers.
        dict(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        ),

        # Fallback to the simplest constructor if the arguments above are incompatible.
        dict(lang=lang),

        # Compatibility fallback for older PaddleOCR versions.
        dict(lang=lang, use_angle_cls=False),
    ]

    last_err = None
    for kwargs in candidates:
        try:
            print(f"[INIT] trying PaddleOCR args: {kwargs}")
            return PaddleOCR(**kwargs)
        except Exception as e:
            last_err = e
            print(f"[INIT] failed PaddleOCR args: {kwargs} -> {repr(e)}")

    raise RuntimeError(f"Failed to initialize PaddleOCR: {last_err}")


def walk_ocr_result(obj):
    """
    Extract text/confidence pairs from PaddleOCR 2.x or 3.x results.
    Output: list[dict], for example [{"text": "...", "conf": 0.98}, ...].
    """
    out = []

    def add(text, conf=None):
        text = str(text).strip()
        if not text:
            return
        try:
            conf = float(conf)
        except Exception:
            conf = None
        out.append({"text": text, "conf": conf})

    def walk(x):
        if x is None:
            return

        # PaddleOCR 3.x may return a dict containing rec_texts / rec_scores.
        if isinstance(x, dict):
            texts = (
                x.get("rec_texts")
                or x.get("texts")
                or x.get("text")
                or x.get("ocr_texts")
            )
            scores = (
                x.get("rec_scores")
                or x.get("scores")
                or x.get("confidences")
                or x.get("rec_score")
            )

            if isinstance(texts, list):
                if isinstance(scores, list):
                    for t, s in zip(texts, scores):
                        add(t, s)
                else:
                    for t in texts:
                        add(t, None)

            for v in x.values():
                if isinstance(v, (list, tuple, dict)):
                    walk(v)

            return

        if isinstance(x, (list, tuple)):
            # Common PaddleOCR 2.x format: [box, (text, score)].
            if (
                len(x) == 2
                and isinstance(x[1], (list, tuple))
                and len(x[1]) >= 2
                and isinstance(x[1][0], str)
            ):
                add(x[1][0], x[1][1])
                return

            # It may also be a direct (text, score) tuple.
            if len(x) >= 2 and isinstance(x[0], str) and isinstance(x[1], (float, int)):
                add(x[0], x[1])
                return

            for item in x:
                walk(item)

    walk(obj)

    # Remove exactly duplicated OCR records.
    seen = set()
    dedup = []
    for item in out:
        key = (item["text"], item["conf"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(item)

    return dedup


def run_ocr_one_image(ocr, image_path: Path):
    # PaddleOCR 2.x
    if hasattr(ocr, "ocr"):
        try:
            result = ocr.ocr(str(image_path), cls=True)
            return walk_ocr_result(result)
        except TypeError:
            result = ocr.ocr(str(image_path))
            return walk_ocr_result(result)

    # PaddleOCR 3.x
    if hasattr(ocr, "predict"):
        result = ocr.predict(str(image_path))
        return walk_ocr_result(result)

    raise RuntimeError("Unknown PaddleOCR object: no ocr() or predict() method")


def load_or_run_ocr(ocr, image_path: Path, cache_path: Path, min_conf: float, no_cache: bool):
    if cache_path.exists() and not no_cache:
        with cache_path.open("r", encoding="utf-8") as f:
            items = json.load(f)
    else:
        items = run_ocr_one_image(ocr, image_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)

    filtered = []
    for item in items:
        text = item.get("text", "")
        conf = item.get("conf", None)

        if conf is not None and conf < min_conf:
            continue

        if str(text).strip():
            filtered.append(item)

    return filtered


def evaluate_one_image(ocr_items, summary: str, mode: str):
    summary_norm = normalize_text(summary, mode=mode)
    summary_numbers = extract_summary_numbers(summary)

    text_units = []
    number_units = []

    for item in ocr_items:
        raw_text = item.get("text", "")
        t_units, n_units = split_ocr_text_units(raw_text)
        text_units.extend(t_units)
        number_units.extend(n_units)

    text_rows = []
    text_total_chars = 0
    text_matched_chars = 0
    text_matched_units = 0

    for unit in text_units:
        unit_norm = normalize_text(unit, mode=mode)
        if not unit_norm:
            continue

        matched = unit_norm in summary_norm

        text_total_chars += len(unit_norm)
        if matched:
            text_matched_chars += len(unit_norm)
            text_matched_units += 1

        text_rows.append(
            {
                "ocr_text": unit,
                "normalized": unit_norm,
                "matched": matched,
            }
        )

    num_rows = []
    num_total = 0
    num_matched = 0

    for num in number_units:
        num_norm = normalize_number(num)
        if not num_norm:
            continue

        matched = num_norm in summary_numbers

        num_total += 1
        if matched:
            num_matched += 1

        num_rows.append(
            {
                "ocr_number": num,
                "normalized": num_norm,
                "matched": matched,
            }
        )

    text_unit_recall = text_matched_units / len(text_rows) if text_rows else None
    text_char_recall = text_matched_chars / text_total_chars if text_total_chars else None
    numeric_token_recall = num_matched / num_total if num_total else None

    return {
        "text_units": len(text_rows),
        "text_matched_units": text_matched_units,
        "text_total_chars": text_total_chars,
        "text_matched_chars": text_matched_chars,
        "text_unit_recall": text_unit_recall,
        "text_char_recall": text_char_recall,
        "numeric_tokens": num_total,
        "numeric_matched_tokens": num_matched,
        "numeric_token_recall": numeric_token_recall,
        "unmatched_text": [r["ocr_text"] for r in text_rows if not r["matched"]],
        "matched_text": [r["ocr_text"] for r in text_rows if r["matched"]],
        "unmatched_numbers": [r["ocr_number"] for r in num_rows if not r["matched"]],
        "matched_numbers": [r["ocr_number"] for r in num_rows if r["matched"]],
    }


def safe_mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def pct(x):
    if x is None:
        return "NA"
    return f"{x * 100:.2f}%"


def process_split(
    split: str,
    images_dir: Path,
    summary_path: Path,
    output_dir: Path,
    ocr,
    args,
):
    print(f"\n[PROCESS] split={split}")
    print(f"[IMAGES]  {images_dir}")
    print(f"[SUMMARY] {summary_path}")

    records = load_jsonl_summary(summary_path)
    if args.limit and args.limit > 0:
        records = records[: args.limit]

    split_out_dir = output_dir / split
    split_out_dir.mkdir(parents=True, exist_ok=True)

    image_metrics_path = split_out_dir / "image_metrics.jsonl"
    low_txt_path = split_out_dir / f"low_text_below_{int(args.threshold * 100)}.txt"
    low_detail_path = split_out_dir / f"low_text_below_{int(args.threshold * 100)}_details.tsv"

    metrics = []
    missing_images = 0
    ocr_error = 0

    with image_metrics_path.open("w", encoding="utf-8") as fout:
        for rec in tqdm(records, desc=f"OCR+eval {split}"):
            imagename = rec["imagename"]
            summary = rec["summary"]

            image_path = resolve_image_path(images_dir, imagename)
            if image_path is None:
                missing_images += 1
                m = {
                    "split": split,
                    "imagename": imagename,
                    "error": "missing_image",
                }
                metrics.append(m)
                fout.write(json.dumps(m, ensure_ascii=False) + "\n")
                continue

            cache_path = output_dir / "ocr_cache" / split / f"{image_path.name}.ocr.json"

            try:
                ocr_items = load_or_run_ocr(
                    ocr=ocr,
                    image_path=image_path,
                    cache_path=cache_path,
                    min_conf=args.min_conf,
                    no_cache=args.no_cache,
                )
            except Exception as e:
                ocr_error += 1
                m = {
                    "split": split,
                    "imagename": imagename,
                    "image_path": str(image_path),
                    "error": f"ocr_error: {repr(e)}",
                }
                metrics.append(m)
                fout.write(json.dumps(m, ensure_ascii=False) + "\n")
                continue

            ev = evaluate_one_image(
                ocr_items=ocr_items,
                summary=summary,
                mode=args.mode,
            )

            m = {
                "split": split,
                "imagename": imagename,
                "image_path": str(image_path),
                "mode": args.mode,
                "ocr_items": len(ocr_items),
                **ev,
            }

            metrics.append(m)
            fout.write(json.dumps(m, ensure_ascii=False) + "\n")

    valid = [m for m in metrics if "error" not in m]

    macro_text_unit = safe_mean([m.get("text_unit_recall") for m in valid])
    macro_text_char = safe_mean([m.get("text_char_recall") for m in valid])
    macro_num = safe_mean([m.get("numeric_token_recall") for m in valid])

    total_text_chars = sum(m.get("text_total_chars", 0) for m in valid)
    total_text_matched_chars = sum(m.get("text_matched_chars", 0) for m in valid)
    micro_text_char = (
        total_text_matched_chars / total_text_chars if total_text_chars else None
    )

    total_text_units = sum(m.get("text_units", 0) for m in valid)
    total_text_matched_units = sum(m.get("text_matched_units", 0) for m in valid)
    micro_text_unit = (
        total_text_matched_units / total_text_units if total_text_units else None
    )

    total_num = sum(m.get("numeric_tokens", 0) for m in valid)
    total_num_matched = sum(m.get("numeric_matched_tokens", 0) for m in valid)
    micro_num = total_num_matched / total_num if total_num else None

    low_items = [
        m
        for m in valid
        if m.get("text_char_recall") is not None
        and m["text_char_recall"] < args.threshold
    ]

    with low_txt_path.open("w", encoding="utf-8") as f:
        for m in low_items:
            f.write(m["imagename"] + "\n")

    with low_detail_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "imagename",
                "text_char_recall",
                "text_unit_recall",
                "numeric_token_recall",
                "unmatched_text_top20",
            ]
        )
        for m in low_items:
            writer.writerow(
                [
                    m["imagename"],
                    "" if m.get("text_char_recall") is None else f"{m['text_char_recall']:.6f}",
                    "" if m.get("text_unit_recall") is None else f"{m['text_unit_recall']:.6f}",
                    "" if m.get("numeric_token_recall") is None else f"{m['numeric_token_recall']:.6f}",
                    " || ".join(m.get("unmatched_text", [])[:20]),
                ]
            )

    summary = {
        "split": split,
        "mode": args.mode,
        "threshold": args.threshold,
        "records": len(records),
        "valid_images": len(valid),
        "missing_images": missing_images,
        "ocr_error": ocr_error,
        "low_text_below_threshold": len(low_items),
        "macro_avg_text_unit_recall": macro_text_unit,
        "macro_avg_text_char_recall": macro_text_char,
        "macro_avg_numeric_token_recall": macro_num,
        "micro_avg_text_unit_recall": micro_text_unit,
        "micro_avg_text_char_recall": micro_text_char,
        "micro_avg_numeric_token_recall": micro_num,
        "total_text_units": total_text_units,
        "total_text_matched_units": total_text_matched_units,
        "total_text_chars": total_text_chars,
        "total_text_matched_chars": total_text_matched_chars,
        "total_numeric_tokens": total_num,
        "total_numeric_matched_tokens": total_num_matched,
        "image_metrics_jsonl": str(image_metrics_path),
        "low_txt": str(low_txt_path),
        "low_detail_tsv": str(low_detail_path),
    }

    with (split_out_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[RESULT] split={split}")
    print(f"  valid_images                    = {len(valid)}")
    print(f"  missing_images                  = {missing_images}")
    print(f"  ocr_error                       = {ocr_error}")
    print(f"  macro_avg_text_char_recall      = {pct(macro_text_char)}")
    print(f"  micro_avg_text_char_recall      = {pct(micro_text_char)}")
    print(f"  macro_avg_text_unit_recall      = {pct(macro_text_unit)}")
    print(f"  micro_avg_text_unit_recall      = {pct(micro_text_unit)}")
    print(f"  macro_avg_numeric_token_recall  = {pct(macro_num)}")
    print(f"  micro_avg_numeric_token_recall  = {pct(micro_num)}")
    print(f"  low_text_below_{int(args.threshold * 100)}              = {len(low_items)}")
    print(f"  low_txt                         = {low_txt_path}")
    print(f"  detail_tsv                      = {low_detail_path}")
    print(f"  image_metrics                   = {image_metrics_path}")

    return summary


def write_overall_csv(output_dir: Path, summaries):
    path = output_dir / "split_metrics.csv"
    fields = [
        "split",
        "records",
        "valid_images",
        "missing_images",
        "ocr_error",
        "low_text_below_threshold",
        "macro_avg_text_char_recall",
        "micro_avg_text_char_recall",
        "macro_avg_text_unit_recall",
        "micro_avg_text_unit_recall",
        "macro_avg_numeric_token_recall",
        "micro_avg_numeric_token_recall",
        "total_text_units",
        "total_text_matched_units",
        "total_text_chars",
        "total_text_matched_chars",
        "total_numeric_tokens",
        "total_numeric_matched_tokens",
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s.get(k) for k in fields})

    print(f"\n[WRITE] {path}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--real_images",
        default="/data2/caoruping/DataMFM/data/real/images",
    )
    parser.add_argument(
        "--synthetic_images",
        default="/data2/caoruping/DataMFM/data/synthetic/images",
    )
    parser.add_argument(
        "--real_summary",
        default="/data2/caoruping/DataMFM/challenge/baseline/real/chart2summary_predictions.jsonl",
    )
    parser.add_argument(
        "--synthetic_summary",
        default="/data2/caoruping/DataMFM/challenge/baseline/synthetic/chart2summary_predictions.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="/data2/caoruping/DataMFM/challenge/baseline/ocr_text_copy_coverage",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="Write imagenames below this text_char_recall threshold to txt.",
    )
    parser.add_argument(
        "--mode",
        choices=["strict", "relaxed"],
        default="relaxed",
        help=(
            "strict is exact; relaxed ignores case, spaces, punctuation, and "
            "footnote marks, but does not perform synonym replacement."
        ),
    )
    parser.add_argument(
        "--min_conf",
        type=float,
        default=0.5,
        help="Ignore OCR spans with confidence below this value.",
    )
    parser.add_argument(
        "--lang",
        default="en",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Debug mode: if >0, run only the first N samples per split.",
    )
    parser.add_argument(
        "--no_cache",
        action="store_true",
        help="Ignore existing OCR cache and force OCR to run again.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[INIT] PaddleOCR loading...")
    ocr = make_paddle_ocr(lang=args.lang)
    print("[INIT] PaddleOCR loaded.")

    summaries = []

    summaries.append(
        process_split(
            split="real",
            images_dir=Path(args.real_images),
            summary_path=Path(args.real_summary),
            output_dir=output_dir,
            ocr=ocr,
            args=args,
        )
    )

    summaries.append(
        process_split(
            split="synthetic",
            images_dir=Path(args.synthetic_images),
            summary_path=Path(args.synthetic_summary),
            output_dir=output_dir,
            ocr=ocr,
            args=args,
        )
    )

    write_overall_csv(output_dir, summaries)

    print("\n[DONE]")


if __name__ == "__main__":
    main()
