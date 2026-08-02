"""
train_lilt.py — LiLT baseline on the identical CORD split used for LayoutLMv3.

Purpose: give the LayoutLMv3-CORD result an architectural comparator, as every
reference paper in this project's literature review does. LiLT is the closest
one available — the LayoutLMv3 paper itself benchmarks against it.

WHAT DIFFERS FROM train_layoutlm.py, AND WHY
--------------------------------------------
LiLT is text + layout only; it has NO image branch. `LiltForTokenClassification.
forward()` accepts input_ids/bbox/attention_mask but not `pixel_values`, so the
LayoutLMv3Processor path cannot be reused. This script therefore:

  * encodes with LayoutLMv3TokenizerFast (words + boxes, no image). LiLT-roberta
    and LayoutLMv3 share the RoBERTa vocabulary, so token ids are compatible —
    asserted at startup rather than assumed.
  * emits no pixel_values. `collate_encoded` is reused unchanged: it stacks
    whatever keys are present.

EVERYTHING ELSE IS SHARED with the LayoutLMv3 run so the comparison is
apples-to-apples: the same build_cord_dataset() output, the same
build_label_maps(), the same augmentation, the same class-weighted loss, the
same metrics, and the same TrainingArguments.

Usage:
    python train_lilt.py --cord-base --output-dir ./smartbiz_lilt_model_cord
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, cast

import torch
from transformers import (
    EarlyStoppingCallback,
    LayoutLMv3TokenizerFast,
    LiltForTokenClassification,
    TrainingArguments,
)

from datasets import DatasetDict
from dataset_prep import (
    CORD_DATASET_ID,
    build_cord_dataset,
    build_label_maps,
    report_category_mapping,
)
from train_layoutlm import (
    WeightedLossTrainer,
    _enforce_accelerator,
    augment_tokens_and_boxes,
    build_compute_metrics,
    collate_encoded,
    compute_class_weights,
)

# LayoutLMv3's tokenizer supplies the words+boxes encoding LiLT needs.
_TOKENIZER_SOURCE = "microsoft/layoutlmv3-base"


def prepare_for_lilt(
    dataset_dict: DatasetDict,
    label2id: Dict[str, int],
    max_length: int = 512,
    map_batch_size: int = 1,
    bbox_jitter: int = 5,
    text_noise_prob: float = 0.05,
    augment_train: bool = True,
):
    """Encode words+boxes for LiLT. Same contract as the LayoutLMv3 path, minus images."""
    tokenizer = LayoutLMv3TokenizerFast.from_pretrained(_TOKENIZER_SOURCE)

    def make_encode_fn(apply_augmentation: bool):
        # Created once and never reseeded, so it advances per epoch (see T-2 in
        # train_layoutlm.py). Deterministic because dataloader_num_workers=0.
        rng = random.Random(42) if apply_augmentation else None

        def encode_batch(examples: Dict[str, Any]) -> Dict[str, Any]:
            batch_tokens = examples["tokens"]
            batch_boxes = examples["bboxes"]

            if apply_augmentation and rng is not None:
                aug_t, aug_b = [], []
                for toks, boxes in zip(batch_tokens, batch_boxes):
                    t, b = augment_tokens_and_boxes(
                        toks, boxes, bbox_jitter=bbox_jitter,
                        text_noise_prob=text_noise_prob, rng=rng,
                    )
                    aug_t.append(t)
                    aug_b.append(b)
                batch_tokens, batch_boxes = aug_t, aug_b

            encodings = tokenizer(
                text=batch_tokens,
                boxes=batch_boxes,
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )

            batch_labels: List[List[int]] = []
            for bi in range(len(examples["tokens"])):
                word_ids = encodings.word_ids(batch_index=bi)
                word_labels = examples["ner_tags"][bi]
                encoded: List[int] = []
                prev = None
                for w_idx in word_ids:
                    if w_idx is None:
                        encoded.append(-100)
                    elif w_idx != prev:
                        raw = word_labels[w_idx] if w_idx < len(word_labels) else "O"
                        encoded.append(label2id.get(raw, label2id["O"]))
                    else:
                        encoded.append(-100)
                    prev = w_idx
                batch_labels.append(encoded)

            out = dict(encodings)
            out.pop("pixel_values", None)   # LiLT has no image branch
            out["labels"] = batch_labels
            return out

        return encode_batch

    encoded = {}
    for split_name in dataset_dict.keys():
        split = dataset_dict[split_name]
        if augment_train and split_name == "train":
            encoded[split_name] = split.with_transform(make_encode_fn(True))
            print(f"       {split_name}: per-epoch augmentation via with_transform "
                  f"({len(split)} samples)")
        else:
            encoded[split_name] = split.map(
                make_encode_fn(False), batched=True, batch_size=map_batch_size,
                remove_columns=split.column_names, desc=f"Encoding {split_name}",
            )
    return DatasetDict(encoded), tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="LiLT baseline on CORD")
    parser.add_argument("--base-model", default="SCUT-DLVCLab/lilt-roberta-en-base")
    parser.add_argument("--output-dir", default="./smartbiz_lilt_model_cord")
    parser.add_argument("--cord-base", nargs="?", const=CORD_DATASET_ID, default=CORD_DATASET_ID)
    parser.add_argument("--cord-cache-dir", default="./.cord_cache")
    parser.add_argument("--cord-max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--map-batch-size", type=int, default=1)
    # Defaults deliberately identical to the Round 1 LayoutLMv3 run.
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bbox-jitter", type=int, default=5)
    parser.add_argument("--text-noise-prob", type=float, default=0.05)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--class-weight-smoothing", type=float, default=0.15)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    device_type = _enforce_accelerator()
    if device_type == "cpu" and not args.allow_cpu:
        print("Aborting. Use --allow-cpu to force CPU training.")
        sys.exit(1)
    use_fp16 = (device_type == "cuda") and not args.no_fp16

    print("[1/5] Loading CORD (same loader and splits as the LayoutLMv3 run)...")
    dataset_dict = build_cord_dataset(
        cache_dir=args.cord_cache_dir,
        dataset_id=args.cord_base,
        max_samples_per_split=args.cord_max_samples,
    )
    report_category_mapping()
    label2id, id2label = build_label_maps(dataset_dict)
    print(f"       Labels ({len(label2id)}): {sorted(label2id.keys())}")
    print(f"       train={len(dataset_dict['train'])} "
          f"validation={len(dataset_dict['validation'])} test={len(dataset_dict['test'])}")

    print("[2/5] Encoding (words + boxes, no image branch)...")
    encoded_dataset, tokenizer = prepare_for_lilt(
        dataset_dict=dataset_dict, label2id=label2id,
        max_length=args.max_length, map_batch_size=args.map_batch_size,
        bbox_jitter=args.bbox_jitter, text_noise_prob=args.text_noise_prob,
        augment_train=not args.no_augmentation,
    )

    class_weights = None
    if not args.no_class_weights:
        print("[3/5] Computing class weights (from raw ner_tags)...")
        class_weights = compute_class_weights(
            dataset_dict["train"], label2id, smoothing=args.class_weight_smoothing)
    else:
        print("[3/5] Class weighting disabled.")

    print("[4/5] Loading LiLT...")
    model = LiltForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(label2id),
        id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True,
    )

    # LiLT-roberta and LayoutLMv3 both use the RoBERTa vocabulary. Verify rather
    # than assume — a mismatch here would silently train on wrong token ids.
    vocab_model = model.config.vocab_size
    vocab_tok = len(tokenizer)
    print(f"       model vocab={vocab_model}  tokenizer vocab={vocab_tok}")
    if vocab_model != vocab_tok:
        raise SystemExit(
            f"Vocabulary mismatch: LiLT expects {vocab_model} but "
            f"{_TOKENIZER_SOURCE} has {vocab_tok}. The comparison would be invalid."
        )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"       parameters: {n_params:,}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1",
        greater_is_better=True, save_total_limit=3,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine_with_restarts",
        remove_unused_columns=False,      # lazy with_transform split
        fp16=use_fp16,
        dataloader_pin_memory=(device_type == "cuda"),
        dataloader_num_workers=0,         # Windows + CUDA fork deadlock
        logging_steps=20, logging_first_step=True,
        seed=args.seed, report_to="none",
    )

    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        model=model, args=training_args,
        train_dataset=encoded_dataset["train"],
        eval_dataset=encoded_dataset["validation"],
        data_collator=collate_encoded,
        compute_metrics=build_compute_metrics(id2label),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )

    print("[5/5] Training LiLT...")
    started = time.time()
    trainer.train()
    wall_clock = time.time() - started

    print("\n" + "=" * 60)
    print("  FINAL EVALUATION (LiLT baseline)")
    print("=" * 60)
    val_metrics = trainer.evaluate(eval_dataset=cast(Any, encoded_dataset["validation"]))
    print(f"  Validation F1: {val_metrics.get('eval_f1', 0):.4f}")
    test_metrics = trainer.evaluate(eval_dataset=cast(Any, encoded_dataset["test"]))
    print(f"  Test F1:       {test_metrics.get('eval_f1', 0):.4f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    with open(out_dir / "id2label.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, indent=2)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "validation": val_metrics, "test": test_metrics,
            "config": {
                "architecture": "LiLT (text+layout, no image branch)",
                "base_model": args.base_model,
                "parameters": n_params,
                "wall_clock_seconds": round(wall_clock, 1),
                "epochs_trained": trainer.state.epoch,
                "optimizer_steps": trainer.state.global_step,
                "learning_rate": args.learning_rate,
                "label_smoothing": args.label_smoothing,
                "augmentation": not args.no_augmentation,
                "class_weights": not args.no_class_weights,
                "seed": args.seed, "fp16": use_fp16,
            },
        }, f, indent=2)

    print(f"\nLiLT baseline saved to: {out_dir}")
    print(f"Wall-clock training time: {wall_clock / 60:.1f} min")


if __name__ == "__main__":
    main()
