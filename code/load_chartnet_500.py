import argparse
import json
from pathlib import Path

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm


def save_image(image_obj, save_path: Path):
    """
    Save the Hugging Face Dataset image field to disk.
    The value is usually a PIL image, but it may also be a dict or path.
    """
    if isinstance(image_obj, Image.Image):
        img = image_obj.convert("RGB")
    elif isinstance(image_obj, dict):
        if "path" in image_obj and image_obj["path"] is not None:
            img = Image.open(image_obj["path"]).convert("RGB")
        elif "bytes" in image_obj and image_obj["bytes"] is not None:
            import io
            img = Image.open(io.BytesIO(image_obj["bytes"])).convert("RGB")
        else:
            raise ValueError("Unsupported image dict format.")
    else:
        img = Image.open(image_obj).convert("RGB")

    img.save(save_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--subset", type=str, default="human_verified")
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer_size", type=int, default=500)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    gt_path = out_dir / "gt.jsonl"

    print(f"Loading ChartNet subset={args.subset} with streaming=True")

    ds = load_dataset(
        "ibm-granite/ChartNet",
        name=args.subset,
        split="train",
        streaming=True,
    )

    # Shuffle in streaming mode without downloading the full dataset first.
    ds = ds.shuffle(seed=args.seed, buffer_size=args.buffer_size)

    count = 0

    with open(gt_path, "w", encoding="utf-8") as f:
        for ex in tqdm(ds, total=args.num_samples, desc="Saving ChartNet samples"):
            if count >= args.num_samples:
                break

            sample_id = str(ex.get("id", count))
            safe_id = sample_id.replace("/", "_").replace("\\", "_")
            image_name = f"{safe_id}.png"
            image_path = image_dir / image_name

            try:
                save_image(ex["image"], image_path)
            except Exception as e:
                print(f"[WARN] failed to save image id={sample_id}, error={e}")
                continue

            item = {
                "id": sample_id,
                "imagename": image_name,
                "image_path": str(image_path),
                "csv": ex.get("csv", ""),
                "summary": ex.get("summary", ""),
                "chart_type": ex.get("chart_type", ""),
                "library": ex.get("library", ""),
            }

            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1

    print(f"Saved {count} samples")
    print(f"Images: {image_dir}")
    print(f"GT: {gt_path}")


if __name__ == "__main__":
    main()
