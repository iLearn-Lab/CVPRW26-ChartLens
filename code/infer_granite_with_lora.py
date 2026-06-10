import os
import sys
import argparse

# ============================================================
# Parse gpu_id before importing torch.
# Example:
#   --gpu_id 0  -> use physical GPU 0
#   --gpu_id 1  -> use physical GPU 1
#
# After CUDA_VISIBLE_DEVICES is set, the process still sees cuda:0.
# That cuda:0 is mapped to the selected physical GPU.
# ============================================================
def get_gpu_id_before_torch_import():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--gpu_id", type=str, default="1")
    pre_args, _ = pre_parser.parse_known_args()
    return pre_args.gpu_id


GPU_ID = get_gpu_id_before_torch_import()
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import json
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_images(split_dir: Path):
    images = []
    for p in split_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
    return sorted(images)


def resize_image(img: Image.Image, max_side: int = 1024) -> Image.Image:
    """
    Limit the longest image side to avoid vision tower OOM on very high-resolution charts.
    max_side=1024 is usually stable; use 768 from the CLI if OOM persists.
    """
    if max_side is None or max_side <= 0:
        return img

    w, h = img.size
    if max(w, h) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def clean_csv_output(text: str) -> str:
    """
    Clean Granite CSV output:
    1. Remove ```csv ... ``` fences.
    2. Remove extra explanatory prefixes.
    3. Keep only CSV-like content when possible.
    """
    if text is None:
        return ""

    text = text.strip()

    m = re.search(r"```(?:csv)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()

    prefixes = [
        "Here is the CSV:",
        "Here is the extracted CSV:",
        "The extracted CSV is:",
        "CSV:",
    ]
    for pre in prefixes:
        if text.lower().startswith(pre.lower()):
            text = text[len(pre):].strip()

    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""

    comma_lines = [i for i, ln in enumerate(lines) if "," in ln]
    if comma_lines:
        start = comma_lines[0]
        lines = lines[start:]

    return "\n".join(lines).strip()


def clean_summary_output(text: str) -> str:
    if text is None:
        return ""

    text = text.strip()

    m = re.search(r"```(?:text)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()

    prefixes = [
        "Here is the summary:",
        "Summary:",
        "The summary is:",
    ]
    for pre in prefixes:
        if text.lower().startswith(pre.lower()):
            text = text[len(pre):].strip()

    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_csv_output(text: str) -> str:
    text = clean_csv_output(text)

    lines = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue

        # Remove Markdown bullets.
        ln = re.sub(r"^[-*]\s*", "", ln)

        # Normalize full-width commas to ASCII commas.
        ln = ln.replace("，", ",")

        # Trim spaces around CSV cells.
        cols = [c.strip() for c in ln.split(",")]
        ln = ",".join(cols)

        lines.append(ln)

    return "\n".join(lines).strip()


def get_model_device(model):
    """
    Return the actual model device.
    With CUDA_VISIBLE_DEVICES=1, cuda:0 maps to physical GPU 1.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0")


def run_inference(model, processor, images, prompts, max_new_tokens=1024):
    conversations = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        for prompt in prompts
    ]

    texts = [
        processor.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
        )
        for conv in conversations
    ]

    target_device = get_model_device(model)

    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
        do_pad=True,
    ).to(target_device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    results = []
    prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()

    for i in range(len(prompts)):
        gen = outputs[i, int(prompt_lens[i]):]
        result = processor.decode(gen, skip_special_tokens=True)
        results.append(result)

    del inputs, outputs
    torch.cuda.empty_cache()

    return results


def process_split(
    split_name: str,
    image_root: Path,
    out_root: Path,
    model,
    processor,
    batch_size: int,
    max_new_tokens_csv: int,
    max_new_tokens_summary: int,
    max_side: int,
):
    # Read images from the benchmark split directory.
    split_dir = image_root / split_name / "images"
    images = collect_images(split_dir)

    if len(images) == 0:
        raise RuntimeError(f"No images found under {split_dir}")

    out_split_dir = out_root / split_name
    out_split_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_split_dir / "chart2csv_predictions.jsonl"
    summary_path = out_split_dir / "chart2summary_predictions.jsonl"

    print(f"[{split_name}] found {len(images)} images")
    print(f"[{split_name}] writing CSV to {csv_path}")
    print(f"[{split_name}] writing summary to {summary_path}")

    with open(csv_path, "w", encoding="utf-8") as f_csv, \
         open(summary_path, "w", encoding="utf-8") as f_sum:

        for start in tqdm(range(0, len(images), batch_size), desc=f"Processing {split_name}"):
            batch_paths = images[start:start + batch_size]
            batch_imgs = []
            valid_paths = []

            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    img = resize_image(img, max_side=max_side)
                    batch_imgs.append(img)
                    valid_paths.append(p)
                except Exception as e:
                    print(f"[WARN] failed to open image: {p}, error={e}")

            if not batch_imgs:
                continue

            csv_prompts = ["<chart2csv>"] * len(batch_imgs)
            raw_csv_results = run_inference(
                model=model,
                processor=processor,
                images=batch_imgs,
                prompts=csv_prompts,
                max_new_tokens=max_new_tokens_csv,
            )

            summary_prompts = ["<chart2summary>"] * len(batch_imgs)
            raw_summary_results = run_inference(
                model=model,
                processor=processor,
                images=batch_imgs,
                prompts=summary_prompts,
                max_new_tokens=max_new_tokens_summary,
            )

            for img_path, raw_csv, raw_summary in zip(
                valid_paths, raw_csv_results, raw_summary_results
            ):
                imagename = img_path.name

                pred_csv = normalize_csv_output(raw_csv)
                pred_summary = clean_summary_output(raw_summary)

                f_csv.write(
                    json.dumps(
                        {
                            "imagename": imagename,
                            "predicted_csv": pred_csv,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                f_sum.write(
                    json.dumps(
                        {
                            "imagename": imagename,
                            "predicted_summary": pred_summary,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                f_csv.flush()
                f_sum.flush()

            del batch_imgs
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data2/caoruping/DataMFM/models/granite-vision-4.1-4b",
    )
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--gpu_id", type=str, default="1", choices=["0", "1"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_new_tokens_csv", type=int, default=1024)
    parser.add_argument("--max_new_tokens_summary", type=int, default=1024)
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--splits", nargs="+", default=["real", "synthetic"])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Please check the GPU environment.")

    print("=" * 80)
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("Visible CUDA device count:", torch.cuda.device_count())
    print("Using visible device cuda:0")
    print(f"Physical GPU used: GPU{args.gpu_id}")
    print("CUDA device name:", torch.cuda.get_device_name(0))
    print("=" * 80)

    torch.cuda.set_device(0)

    image_root = Path(args.image_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print("Loading processor:", args.model_path)
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    print("Loading model:", args.model_path)

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    if args.lora_path is not None:
        print("Loading LoRA adapter:", args.lora_path)
        model = PeftModel.from_pretrained(
            model,
            args.lora_path,
        ).eval()

    print("Model first parameter device:", get_model_device(model))

    for split in args.splits:
        process_split(
            split_name=split,
            image_root=image_root,
            out_root=out_root,
            model=model,
            processor=processor,
            batch_size=args.batch_size,
            max_new_tokens_csv=args.max_new_tokens_csv,
            max_new_tokens_summary=args.max_new_tokens_summary,
            max_side=args.max_side,
        )

    print("Done.")


if __name__ == "__main__":
    main()
