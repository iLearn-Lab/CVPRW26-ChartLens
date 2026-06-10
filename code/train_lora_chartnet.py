import os
import argparse
import json
from pathlib import Path


def get_gpu_id_before_torch_import():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--gpu_id", type=str, default="0")
    pre_args, _ = pre_parser.parse_known_args()
    return pre_args.gpu_id


GPU_ID = get_gpu_id_before_torch_import()
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


class ChartNetSFTDataset(Dataset):
    def __init__(self, jsonl_path, processor, max_side=1024):
        self.items = []
        self.processor = processor
        self.max_side = max_side

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.items.append(json.loads(line))

        print(f"[INFO] loaded {len(self.items)} samples from {jsonl_path}")

    def __len__(self):
        return len(self.items)

    def resize_image(self, img):
        if self.max_side is None or self.max_side <= 0:
            return img
        w, h = img.size
        if max(w, h) > self.max_side:
            img = img.copy()
            img.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
        return img

    def build_text(self, prompt, answer=None):
        if answer is None:
            conv = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            return self.processor.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True,
            )

        conv = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": answer},
                ],
            },
        ]
        return self.processor.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=False,
        )

    def __getitem__(self, idx):
        item = self.items[idx]

        image = Image.open(item["image"]).convert("RGB")
        image = self.resize_image(image)

        prompt = item["prompt"]
        answer = item["answer"]

        full_text = self.build_text(prompt, answer)
        prompt_text = self.build_text(prompt, answer=None)

        full_inputs = self.processor(
            text=full_text,
            images=image,
            return_tensors="pt",
            padding=False,
            do_pad=True,
        )

        prompt_inputs = self.processor(
            text=prompt_text,
            images=image,
            return_tensors="pt",
            padding=False,
            do_pad=True,
        )

        input_ids = full_inputs["input_ids"][0]
        attention_mask = full_inputs["attention_mask"][0]

        labels = input_ids.clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        labels[:prompt_len] = -100

        # Do not compute loss on pad tokens.
        if self.processor.tokenizer.pad_token_id is not None:
            labels[input_ids == self.processor.tokenizer.pad_token_id] = -100

        sample = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        # Granite Vision processors usually return pixel_values and related tensors.
        for k, v in full_inputs.items():
            if k not in sample and torch.is_tensor(v):
                sample[k] = v[0]

        return sample


class DataCollatorForVisionSFT:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id

    def __call__(self, features):
        max_len = max(x["input_ids"].shape[0] for x in features)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for x in features:
            input_ids = x["input_ids"]
            attention_mask = x["attention_mask"]
            labels = x["labels"]

            pad_len = max_len - input_ids.shape[0]

            batch_input_ids.append(
                torch.cat([
                    torch.full((pad_len,), self.pad_token_id, dtype=input_ids.dtype),
                    input_ids,
                ])
            )
            batch_attention_mask.append(
                torch.cat([
                    torch.zeros((pad_len,), dtype=attention_mask.dtype),
                    attention_mask,
                ])
            )
            batch_labels.append(
                torch.cat([
                    torch.full((pad_len,), -100, dtype=labels.dtype),
                    labels,
                ])
            )

        batch = {
            "input_ids": torch.stack(batch_input_ids, dim=0),
            "attention_mask": torch.stack(batch_attention_mask, dim=0),
            "labels": torch.stack(batch_labels, dim=0),
        }

        # Preserve image-related tensors from the processor output.
        image_keys = [k for k in features[0].keys() if k not in batch]
        for k in image_keys:
            vals = [x[k] for x in features if k in x]
            if len(vals) == len(features) and torch.is_tensor(vals[0]):
                try:
                    batch[k] = torch.stack(vals, dim=0)
                except Exception:
                    pass

        return batch


def print_trainable_parameters(model):
    trainable = 0
    total = 0
    for _, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"[INFO] trainable params: {trainable} / {total} = {100 * trainable / total:.4f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--val_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--gpu_id", type=str, default="0")

    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    print("=" * 80)
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("Visible CUDA device count:", torch.cuda.device_count())
    print("CUDA device name:", torch.cuda.get_device_name(0))
    print("=" * 80)

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model_kwargs = dict(
        trust_remote_code=True,
        device_map="auto",
        dtype=torch.bfloat16,
    )

    if args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        **model_kwargs,
    )

    model.config.use_cache = False

    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)

    # Apply LoRA only to language-model linear layers to avoid overfitting the vision tower on 500 samples.
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    train_dataset = ChartNetSFTDataset(
        args.train_jsonl,
        processor=processor,
        max_side=args.max_side,
    )
    val_dataset = ChartNetSFTDataset(
        args.val_jsonl,
        processor=processor,
        max_side=args.max_side,
    )

    collator = DataCollatorForVisionSFT(processor.tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        weight_decay=0.0,
        bf16=True,
        fp16=False,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if args.use_4bit else "adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    trainer.train()

    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    print(f"[DONE] LoRA adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
