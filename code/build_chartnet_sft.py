import json
import random
import argparse
from pathlib import Path


def load_gt(path: Path):
    if path.suffix.lower() == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return list(data.values())

    raise ValueError(f"Unsupported GT format: {path}")


def clean_text(x):
    if x is None:
        return ""
    return str(x).replace("\r\n", "\n").replace("\r", "\n").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv_repeat", type=int, default=2)
    parser.add_argument("--summary_repeat", type=int, default=1)
    args = parser.parse_args()

    gt_path = Path(args.gt_path)
    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_gt(gt_path)

    valid_rows = []
    for row in rows:
        imagename = row.get("imagename") or row.get("image") or row.get("filename")
        if not imagename:
            continue

        image_path = image_dir / Path(imagename).name
        if not image_path.exists():
            print(f"[WARN] image not found: {image_path}")
            continue

        csv = clean_text(row.get("csv"))
        summary = clean_text(row.get("summary"))

        if not csv or not summary:
            print(f"[WARN] missing csv/summary: {imagename}")
            continue

        valid_rows.append({
            "id": row.get("id", Path(imagename).stem),
            "imagename": Path(imagename).name,
            "image": str(image_path),
            "csv": csv,
            "summary": summary,
        })

    print(f"[INFO] valid chart samples: {len(valid_rows)}")

    random.seed(args.seed)
    random.shuffle(valid_rows)

    val_n = max(1, int(len(valid_rows) * args.val_ratio))
    val_base = valid_rows[:val_n]
    train_base = valid_rows[val_n:]

    def build_sft(base_rows):
        sft_rows = []

        for row in base_rows:
            # CSV task: repeat samples to prioritize CSV Numeric F1 and Structural Score.
            for k in range(args.csv_repeat):
                sft_rows.append({
                    "id": f"{row['id']}_chart2csv_{k}",
                    "image": row["image"],
                    "imagename": row["imagename"],
                    "task": "chart2csv",
                    "prompt": (
                        "<chart2csv>\n"
                        "Extract the chart data as a valid CSV table. "
                        "Output only CSV content. Do not output explanations, markdown fences, or extra text."
                    ),
                    "answer": row["csv"],
                })

            # Summary task: condition on the GT CSV to improve Numeric Fact F1.
            for k in range(args.summary_repeat):
                sft_rows.append({
                    "id": f"{row['id']}_chart2summary_{k}",
                    "image": row["image"],
                    "imagename": row["imagename"],
                    "task": "chart2summary",
                    "prompt": (
                        "<chart2summary>\n"
                        "Write a concise data-only summary based on the chart and the extracted CSV below. "
                        "Focus on values, rankings, extremes, trends, and comparisons. "
                        "Do not describe chart type, axes, bars, lines, colors, legends, markers, layout, or visual design. "
                        "Do not infer correlation, causation, or relationships; only report visible data comparisons.\n\n"
                        f"Extracted CSV:\n{row['csv']}"
                    ),
                    "answer": row["summary"],
                })

        random.shuffle(sft_rows)
        return sft_rows

    train_sft = build_sft(train_base)
    val_sft = build_sft(val_base)

    for name, data in [("train", train_sft), ("val", val_sft)]:
        out_path = out_dir / f"{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"[INFO] saved {name}: {len(data)} samples -> {out_path}")

    print("[DONE]")


if __name__ == "__main__":
    main()
