"""
train_layoutlm.py — Production-grade LayoutLMv3 fine-tuning for receipt NER.

Upgrades over the baseline script:
  1. GPU enforcement with fp16 mixed-precision training.
  2. Genuinely per-epoch data augmentation (bbox jitter + text noise injection).
  3. Cosine-with-restarts LR scheduler + early stopping.
  4. Class-weighted CrossEntropyLoss to handle severe O-tag imbalance.
  5. Per-class F1 reporting for detailed diagnostics.

Changelog (CORD schema migration):
  T-2: augmentation moved from Dataset.map() to Dataset.with_transform(). map()
       caches its output, so every epoch previously replayed one frozen
       augmented copy despite the docs claiming otherwise. with_transform runs
       per __getitem__, so each epoch now genuinely sees fresh noise.
  T-3: --label-smoothing is now applied inside WeightedLossTrainer. It was a
       silent no-op before: TrainingArguments(label_smoothing_factor=...) is
       consumed by Trainer.compute_loss, which this class fully overrides.
  T-4: empty-split guard on the train merge, matching the val/test paths.
  T-5: metrics.json records epochs and optimizer steps as separate fields.
  B3:  --cord-base loads the CORD dataset (naver-clova-ix/cord-v2).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    EarlyStoppingCallback,
    EvalPrediction,
    LayoutLMv3ForTokenClassification,
    Trainer,
    TrainingArguments,
)

from datasets import concatenate_datasets, Dataset, DatasetDict
from dataset_prep import (
    CORD_DATASET_ID,
    build_cord_dataset,
    build_dataset_dict,
    build_kaggle_dataset,
    build_label_maps,
    load_split,
    report_category_mapping,
)


# ---------------------------------------------------------------------------
# Split merging
# ---------------------------------------------------------------------------
def _merge_split(left, right):
    """Concatenate two splits, tolerating an empty/featureless side (T-4).

    ``Dataset.from_list([])`` carries no schema (``features == {}``), so
    ``concatenate_datasets`` on it either raises or yields a featureless
    dataset depending on the installed ``datasets`` version. The val/test merge
    paths already guarded against this; the train path did not.
    """
    if left is None or len(left) == 0:
        return right
    if right is None or len(right) == 0:
        return left
    return concatenate_datasets([left, right])


# ---------------------------------------------------------------------------
# 0. GPU / Accelerator Check
# ---------------------------------------------------------------------------
def _enforce_accelerator() -> str:
    """Detect hardware accelerator. Abort loudly if none found."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"\n{'=' * 60}")
        print(f"  GPU DETECTED: {device_name}")
        print(f"  VRAM: {vram:.1f} GB")
        print(f"  CUDA version: {getattr(torch.version, 'cuda', 'N/A')}")
        print(f"{'=' * 60}\n")
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print(f"\n{'=' * 60}")
        print(f"  Apple MPS (Metal) backend detected.")
        print(f"  NOTE: fp16 will be disabled (MPS does not support it).")
        print(f"{'=' * 60}\n")
        return "mps"
    else:
        print(f"\n{'=' * 60}")
        # ASCII only: Windows consoles default to cp1252, and printing an emoji
        # here raised UnicodeEncodeError before the CPU warning could be shown —
        # so the script crashed instead of explaining itself.
        print(f"  [!] NO GPU DETECTED - RUNNING ON CPU")
        print(f"  Training will take 10+ hours. This is almost certainly")
        print(f"  not what you want. To continue anyway, re-run with:")
        print(f"    --allow-cpu")
        print(f"{'=' * 60}\n")
        return "cpu"


# ---------------------------------------------------------------------------
# 1. Data Augmentation (applied on-the-fly during training only)
# ---------------------------------------------------------------------------
# Characters that simulate common EasyOCR misreads and receipt noise.
_NOISE_CHARS = list("@#$XxO0Il1")
_NOISE_PREFIXES = ["@", "$", "", "", ""]   # weighted towards no prefix
_NOISE_SUFFIXES = ["X", "x", "PCS", "", "", "", ""]  # weighted towards no suffix


def augment_tokens_and_boxes(
    tokens: List[str],
    bboxes: List[List[int]],
    bbox_jitter: int = 5,
    text_noise_prob: float = 0.05,
    rng: Optional[random.Random] = None,
) -> Tuple[List[str], List[List[int]]]:
    """On-the-fly augmentation for a single example's word-level data.

    Args:
        tokens: List of word strings.
        bboxes: List of [x0, y0, x1, y1] in 0-1000 normalized coords.
        bbox_jitter: Max random shift per coordinate (±N on 0-1000 scale).
        text_noise_prob: Probability of corrupting each token.
        rng: Random generator for reproducibility.

    Returns:
        (augmented_tokens, augmented_bboxes)
    """
    if rng is None:
        rng = random.Random()

    aug_tokens: List[str] = []
    aug_boxes: List[List[int]] = []

    for token, box in zip(tokens, bboxes):
        # --- Bounding box jitter ---
        x0, y0, x1, y1 = box
        x0 = max(0, min(1000, x0 + rng.randint(-bbox_jitter, bbox_jitter)))
        y0 = max(0, min(1000, y0 + rng.randint(-bbox_jitter, bbox_jitter)))
        x1 = max(0, min(1000, x1 + rng.randint(-bbox_jitter, bbox_jitter)))
        y1 = max(0, min(1000, y1 + rng.randint(-bbox_jitter, bbox_jitter)))
        # Ensure valid ordering
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        aug_boxes.append([x0, y0, x1, y1])

        # --- Text noise injection ---
        if rng.random() < text_noise_prob:
            noise_type = rng.randint(0, 3)
            if noise_type == 0:
                # Random prefix (simulates "@" before prices)
                prefix = rng.choice(_NOISE_PREFIXES)
                token = prefix + token
            elif noise_type == 1:
                # Random suffix (simulates "X" after quantities)
                suffix = rng.choice(_NOISE_SUFFIXES)
                token = token + suffix
            elif noise_type == 2:
                # Swap one character with a random noise char
                if len(token) > 0:
                    pos = rng.randint(0, len(token) - 1)
                    token = token[:pos] + rng.choice(_NOISE_CHARS) + token[pos + 1:]
            else:
                # Duplicate a character (OCR stutter)
                if len(token) > 0:
                    pos = rng.randint(0, len(token) - 1)
                    token = token[:pos] + token[pos] + token[pos:]
        aug_tokens.append(token)

    return aug_tokens, aug_boxes


# ---------------------------------------------------------------------------
# 2. Augmented Dataset Preparation
# ---------------------------------------------------------------------------
def prepare_for_layoutlm_with_augmentation(
    dataset_dict,
    label2id: Dict[str, int],
    processor_name: str = "microsoft/layoutlmv3-base",
    max_length: int = 512,
    map_batch_size: int = 1,
    bbox_jitter: int = 5,
    text_noise_prob: float = 0.05,
    augment_train: bool = True,
):
    """Encode splits for LayoutLMv3, augmenting the train split per epoch.

    Augmentation is applied ONLY to the training split. Validation and test
    splits get clean data for fair evaluation.

    T-2 — how augmentation is actually applied:
        The train split uses ``Dataset.with_transform()``, NOT ``Dataset.map()``.
        ``map()`` materialises and caches its output once, so every epoch would
        replay the *same* augmented copy — the previous implementation did this
        while documenting itself as "on-the-fly". ``with_transform`` runs the
        encode function on each ``__getitem__``, so epoch 2 sees different
        jitter and different text noise than epoch 1.

        Reproducibility: a single ``random.Random(42)`` is created here and
        never reset, so it *advances* across epochs rather than restarting.
        The run stays reproducible because ``dataloader_num_workers=0`` (kept
        deliberately to avoid a Windows + CUDA fork deadlock) makes the access
        order deterministic. Raising num_workers would fork the RNG per worker
        and break that guarantee.

        Val/test still use ``map()`` — caching clean encodings is correct there
        and much faster.
    """
    from PIL import Image, ImageFile
    from transformers import LayoutLMv3Processor

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    processor = LayoutLMv3Processor.from_pretrained(processor_name, apply_ocr=False)

    def _safe_open_image(path: Path) -> Image.Image:
        with Image.open(path) as img:
            return img.convert("RGB")

    def make_encode_fn(apply_augmentation: bool):
        """Factory: returns an encode function with or without augmentation.

        The returned closure accepts a batch dict (``{column: [values...]}``)
        and returns encoded model inputs. This shape works for both
        ``Dataset.map(batched=True)`` and ``Dataset.with_transform()`` — the
        latter passes single rows as length-1 batches and unnests the result.
        """
        # Created ONCE per split and never reseeded, so successive calls (i.e.
        # successive epochs) draw fresh values. See the T-2 note above.
        rng = random.Random(42) if apply_augmentation else None

        def encode_batch(examples: Dict[str, Any]) -> Dict[str, Any]:
            images = [_safe_open_image(Path(p)) for p in examples["image_path"]]

            batch_tokens = examples["tokens"]
            batch_boxes = examples["bboxes"]

            if apply_augmentation and rng is not None:
                aug_tokens_list = []
                aug_boxes_list = []
                for tokens, boxes in zip(batch_tokens, batch_boxes):
                    at, ab = augment_tokens_and_boxes(
                        tokens, boxes,
                        bbox_jitter=bbox_jitter,
                        text_noise_prob=text_noise_prob,
                        rng=rng,
                    )
                    aug_tokens_list.append(at)
                    aug_boxes_list.append(ab)
                batch_tokens = aug_tokens_list
                batch_boxes = aug_boxes_list

            encodings = processor(
                images=images,
                text=batch_tokens,
                boxes=batch_boxes,
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )

            batch_labels: List[List[int]] = []
            for batch_index in range(len(examples["tokens"])):
                word_ids = encodings.word_ids(batch_index=batch_index)
                word_labels = examples["ner_tags"][batch_index]

                encoded_labels: List[int] = []
                previous_word_idx = None
                for word_idx in word_ids:
                    if word_idx is None:
                        encoded_labels.append(-100)
                    elif word_idx != previous_word_idx:
                        raw_label = (
                            word_labels[word_idx]
                            if word_idx < len(word_labels)
                            else "O"
                        )
                        encoded_labels.append(label2id.get(raw_label, label2id["O"]))
                    else:
                        encoded_labels.append(-100)
                    previous_word_idx = word_idx

                batch_labels.append(encoded_labels)

            encodings["labels"] = batch_labels
            return dict(encodings)

        return encode_batch

    from datasets import DatasetDict

    encoded_splits = {}
    for split_name in dataset_dict.keys():
        split = dataset_dict[split_name]
        do_augment = augment_train and split_name == "train"

        if do_augment:
            # T-2: with_transform, NOT map() — re-runs per access so each epoch
            # draws fresh augmentation instead of replaying one cached copy.
            encoded_splits[split_name] = split.with_transform(
                make_encode_fn(apply_augmentation=True)
            )
            print(f"       {split_name}: per-epoch augmentation via with_transform "
                  f"({len(split)} samples, encoded lazily)")
        else:
            encoded_splits[split_name] = split.map(
                make_encode_fn(apply_augmentation=False),
                batched=True,
                batch_size=map_batch_size,
                remove_columns=split.column_names,
                desc=f"Encoding {split_name}",
            )

    return DatasetDict(encoded_splits), processor


# ---------------------------------------------------------------------------
# 2b. Collator
# ---------------------------------------------------------------------------
def collate_encoded(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Stack already-padded encodings into a batch.

    Replaces DataCollatorForTokenClassification, which cannot be used here:
    it delegates to ``tokenizer.pad()``, and that chokes on LayoutLMv3's
    ``pixel_values`` (a 3x224x224 nested list per sample, not a 1-D sequence),
    raising "Perhaps your features have excessive nesting".

    No padding logic is needed anyway — both encode paths use
    ``padding="max_length"``, so every field already has a uniform length and
    the images a fixed shape. This just converts to tensors and stacks.
    """
    batch: Dict[str, torch.Tensor] = {}
    for key in features[0]:
        values = [f[key] for f in features]
        if torch.is_tensor(values[0]):
            batch[key] = torch.stack(values)
        else:
            batch[key] = torch.tensor(np.asarray(values))
    # CrossEntropyLoss requires int64 targets; np may infer a narrower int type.
    if "labels" in batch:
        batch["labels"] = batch["labels"].long()
    if "pixel_values" in batch:
        batch["pixel_values"] = batch["pixel_values"].float()
    return batch


# ---------------------------------------------------------------------------
# 3. Class-Weighted Trainer
# ---------------------------------------------------------------------------
class WeightedLossTrainer(Trainer):
    """Custom Trainer that uses class-weighted CrossEntropyLoss.

    This forces the model to pay more attention to rare entity tags
    (e.g., B-UNIT_PRICE, B-QUANTITY) instead of being dominated by
    the overwhelming number of 'O' tokens.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            class_weights: Per-class weights for CrossEntropyLoss.
            label_smoothing: T-3 — applied here rather than via
                ``TrainingArguments(label_smoothing_factor=...)``. The
                TrainingArguments setting is consumed by the stock
                ``Trainer.compute_loss``, which this class fully overrides, so
                it was previously a silent no-op. Class-weighted loss plus
                label smoothing is standard practice for imbalanced NER.
        """
        super().__init__(**kwargs)
        self._class_weights = class_weights
        self._label_smoothing = float(label_smoothing or 0.0)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):  # type: ignore[override]
        labels = inputs.pop("labels", None)
        outputs = model(**inputs)
        logits = outputs.logits

        loss = None
        if labels is not None:
            weights = (
                self._class_weights.to(logits.device)
                if self._class_weights is not None
                else None
            )
            loss_fn = nn.CrossEntropyLoss(
                weight=weights,
                ignore_index=-100,
                label_smoothing=self._label_smoothing,
            )
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        else:
            loss = outputs.loss

        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# 4. Class Weight Computation
# ---------------------------------------------------------------------------
def compute_class_weights(
    raw_dataset, label2id: Dict[str, int], smoothing: float = 0.1
) -> torch.Tensor:
    """Compute inverse-frequency class weights from the RAW training split.

    Uses smoothed inverse frequency: weight_c = (total / (n_classes * count_c))^smoothing_power
    The `smoothing` parameter (0-1) controls how aggressively rare classes are upweighted.
    A value of 0.1 gives mild balancing; 1.0 gives full inverse-frequency.

    Args:
        raw_dataset: The PRE-encoding split, counted via its ``ner_tags``
            column — not the encoded split's ``labels``.

    Why raw and not encoded (T-2 consequence): the encoded train split is now a
    ``with_transform`` dataset. Reading ``encoded["labels"]`` off it would force
    the transform over every row — slow, and it would derive weights from
    *augmented* text. Counting word-level ``ner_tags`` is both cheaper and more
    faithful. It is also numerically equivalent to the old subword counting,
    which only ever counted the first subword of each word (all others being
    -100), modulo words past the 512-subword truncation boundary.
    """
    num_classes = len(label2id)
    counts = Counter()

    o_id = label2id["O"]
    for tag_seq in raw_dataset["ner_tags"]:
        for tag in tag_seq:
            counts[label2id.get(tag, o_id)] += 1

    total = sum(counts.values())
    weights = torch.ones(num_classes)

    for label_id in range(num_classes):
        count = counts.get(label_id, 1)
        # Smoothed inverse frequency
        raw_weight = total / (num_classes * count)
        weights[label_id] = raw_weight ** smoothing

    # Normalize so mean weight = 1.0
    weights = weights / weights.mean()

    print("\n[class_weights] Label distribution and computed weights:")
    id2label_local = {v: k for k, v in label2id.items()}
    for label_id in range(num_classes):
        label_name = id2label_local.get(label_id, f"ID-{label_id}")
        count = counts.get(label_id, 0)
        pct = 100.0 * count / total if total > 0 else 0
        print(f"  {label_name:20s}: count={count:>7d} ({pct:5.1f}%)  weight={weights[label_id]:.4f}")
    print()

    return weights


# ---------------------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------------------
def build_compute_metrics(id2label: Dict[int, str]):
    import importlib

    seqeval_metrics = importlib.import_module("seqeval.metrics")
    accuracy_score = getattr(seqeval_metrics, "accuracy_score")
    f1_score = getattr(seqeval_metrics, "f1_score")
    precision_score = getattr(seqeval_metrics, "precision_score")
    recall_score = getattr(seqeval_metrics, "recall_score")
    classification_report = getattr(seqeval_metrics, "classification_report")

    label_list = [id2label[idx] for idx in sorted(id2label.keys())]

    def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
        preds = np.argmax(logits, axis=-1)

        true_predictions: List[List[str]] = []
        true_labels: List[List[str]] = []

        for pred_row, label_row in zip(preds, labels):
            pred_tags: List[str] = []
            gold_tags: List[str] = []
            for pred_id, gold_id in zip(pred_row, label_row):
                if gold_id == -100:
                    continue
                pred_tags.append(label_list[int(pred_id)])
                gold_tags.append(label_list[int(gold_id)])

            if gold_tags:
                true_predictions.append(pred_tags)
                true_labels.append(gold_tags)

        # Print per-class report to console for diagnostics
        try:
            report = classification_report(true_labels, true_predictions)
            print(f"\n--- Per-Class Report ---\n{report}")
        except Exception:
            pass

        return {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
            "accuracy": accuracy_score(true_labels, true_predictions),
        }

    return compute_metrics


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune LayoutLMv3 for receipt NER (production-grade)"
    )
    # Data paths
    parser.add_argument("--train-image-dir", default=None,
                        help="Original dataset train image dir. Omit when using --kaggle-base only.")
    parser.add_argument("--train-json-dir",  default=None)
    parser.add_argument("--dev-image-dir",   default=None,
                        help="Original dataset validation image dir.")
    parser.add_argument("--dev-json-dir",    default=None)
    parser.add_argument("--test-image-dir",  default=None,
                        help="Original dataset test image dir.")
    parser.add_argument("--test-json-dir",   default=None)

    # Model
    parser.add_argument("--base-model", default="microsoft/layoutlmv3-base")
    parser.add_argument("--output-dir", default="./smartbiz_layoutlmv3_model")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--map-batch-size", type=int, default=1)

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=20,
                        help="Max epochs (early stopping will halt sooner)")
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05,
                        help="L2 regularization strength")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing factor (0 = disabled)")
    parser.add_argument("--early-stopping-patience", type=int, default=3,
                        help="Stop if val F1 doesn't improve for N evals")
    parser.add_argument("--seed", type=int, default=42)

    # Augmentation
    parser.add_argument("--bbox-jitter", type=int, default=5,
                        help="Max bbox coordinate shift (0-1000 scale)")
    parser.add_argument("--text-noise-prob", type=float, default=0.05,
                        help="Probability of corrupting each text token")
    parser.add_argument("--no-augmentation", action="store_true",
                        help="Disable all data augmentation")

    # Class weighting
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Disable class-weighted loss")
    parser.add_argument("--class-weight-smoothing", type=float, default=0.15,
                        help="Smoothing for inverse-frequency weights (0-1)")

    # Hardware
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Allow training on CPU without aborting")
    parser.add_argument("--no-fp16", action="store_true",
                        help="Disable mixed-precision (fp16) training")
    # Gradient accumulation for effective larger batch on small VRAM
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                        help="Accumulate gradients over N steps (effective batch = train_batch * N)")

    # ── Kaggle dataset integration ──────────────────────────────────────────
    parser.add_argument("--kaggle-base", default=None,
                        help="Path to Kaggle dataset root (contains images/ and annotations.xml). "
                             "Omit to train on the original dataset only.")
    parser.add_argument("--kaggle-val-ratio", type=float, default=0.2,
                        help="Fraction of Kaggle data to hold out as validation (default 0.2)")
    parser.add_argument("--kaggle-test-ratio", type=float, default=0.15,
                        help="Fraction of Kaggle data to hold out as test (default 0.15). "
                             "Split is applied before train/val split.")

    # ── CORD dataset integration ────────────────────────────────────────────
    parser.add_argument("--cord-base", nargs="?", const=CORD_DATASET_ID, default=None,
                        help="Train on CORD (Consolidated Receipt Dataset). Pass the flag "
                             f"alone for '{CORD_DATASET_ID}', or give an alternative "
                             "dataset id / local path. CORD's official train/validation/test "
                             "split is preserved.")
    parser.add_argument("--cord-cache-dir", default="./.cord_cache",
                        help="Where CORD images are materialised to disk (the pipeline reads "
                             "images by path; HF yields in-memory PIL objects).")
    parser.add_argument("--cord-max-samples", type=int, default=None,
                        help="Cap CORD samples per split. For smoke tests only.")

    args = parser.parse_args()

    # --- Accelerator check ---
    device_type = _enforce_accelerator()
    if device_type == "cpu" and not args.allow_cpu:
        print("Aborting. Use --allow-cpu to force CPU training.")
        sys.exit(1)

    use_fp16 = (device_type == "cuda") and not args.no_fp16

    # --- Build raw dataset ---
    # Three independent sources, any combination allowed: original local dirs,
    # Kaggle CVAT, and CORD. Start empty and merge each available source in
    # through _merge_split, which tolerates schemaless empty sides (T-4).
    print("[1/5] Loading dataset splits...")

    _have_original = all([
        args.train_image_dir, args.train_json_dir,
        args.dev_image_dir,   args.dev_json_dir,
        args.test_image_dir,  args.test_json_dir,
    ])
    if not (_have_original or args.kaggle_base or args.cord_base):
        print(
            "[ERROR] No dataset source given. Provide at least one of:\n"
            "  --train-image-dir + --train-json-dir + --dev-* + --test-*   (local dirs)\n"
            "  --kaggle-base <dir>                                          (Kaggle CVAT)\n"
            "  --cord-base                                                  (CORD, from HuggingFace)\n"
            "These can be combined; splits are concatenated per source."
        )
        sys.exit(1)

    _empty = Dataset.from_list([])
    dataset_dict = DatasetDict({"train": _empty, "validation": _empty, "test": _empty})
    _sources: List[str] = []

    # ── Source 1: original local directories ────────────────────────────────
    if _have_original:
        dataset_dict = build_dataset_dict(
            args.train_image_dir,
            args.train_json_dir,
            args.dev_image_dir,
            args.dev_json_dir,
            args.test_image_dir,
            args.test_json_dir,
        )
        _sources.append("original-dirs")
    elif args.test_image_dir and args.test_json_dir:
        # Test dir alone is still usable as a held-out set for the other sources.
        dataset_dict["test"] = Dataset.from_list(
            load_split(args.test_image_dir, args.test_json_dir)
        )
        _sources.append("original-test-only")

    # ── Source 2: CORD ──────────────────────────────────────────────────────
    if args.cord_base:
        print(f"       Loading CORD from: {args.cord_base}")
        cord = build_cord_dataset(
            cache_dir=args.cord_cache_dir,
            dataset_id=args.cord_base,
            max_samples_per_split=args.cord_max_samples,
        )
        for split in ("train", "validation", "test"):
            dataset_dict[split] = _merge_split(dataset_dict[split], cord[split])
        print(f"       CORD added — train:{len(cord['train'])} "
              f"val:{len(cord['validation'])} test:{len(cord['test'])}")
        _sources.append("cord")

    # ── Optional Kaggle CVAT dataset merge ──────────────────────────────────
    kaggle_val_ds = None
    if args.kaggle_base:
        print(f"       Merging Kaggle dataset from: {args.kaggle_base}")
        kaggle_full = build_kaggle_dataset(args.kaggle_base)
        if len(kaggle_full) == 0:
            print("[WARN] Kaggle dataset is empty — skipping merge.")
        else:
            # Step 1: split off test portion first
            test_ratio = max(0.0, min(0.4, args.kaggle_test_ratio))
            if test_ratio > 0 and len(kaggle_full) >= 3:
                ts = kaggle_full.train_test_split(
                    test_size=test_ratio, seed=args.seed, shuffle=True
                )
                kaggle_no_test = ts["train"]
                kaggle_test_ds = ts["test"]
            else:
                kaggle_no_test = kaggle_full
                kaggle_test_ds = Dataset.from_list([])

            # Step 2: split remaining into train/val
            val_ratio  = max(0.0, min(0.5, args.kaggle_val_ratio))
            split_dict = kaggle_no_test.train_test_split(
                test_size=val_ratio, seed=args.seed, shuffle=True
            )
            kaggle_train_ds = split_dict["train"]
            kaggle_val_ds   = split_dict["test"]

            # T-4: all three merges go through the empty-split guard. The train
            # merge previously called concatenate_datasets() unguarded, which
            # breaks in Kaggle-only mode where the train side is a schemaless
            # Dataset.from_list([]).
            n_orig = len(dataset_dict["train"])
            n_kg   = len(kaggle_train_ds)
            dataset_dict["train"]      = _merge_split(dataset_dict["train"], kaggle_train_ds)
            dataset_dict["validation"] = _merge_split(dataset_dict["validation"], kaggle_val_ds)
            dataset_dict["test"]       = _merge_split(dataset_dict["test"], kaggle_test_ds)

            print(f"       Train before Kaggle: {n_orig} samples")
            print(f"       Kaggle train:        {n_kg} samples")
            print(f"       Combined train:      {len(dataset_dict['train'])} samples")
            print(f"       Kaggle val added:    {len(kaggle_val_ds)} samples")
            print(f"       Kaggle test added:   {len(kaggle_test_ds)} samples")
        _sources.append("kaggle")

    # --- Dataset summary ---
    if len(dataset_dict["train"]) == 0:
        print("[ERROR] Training split is empty after loading all sources. Nothing to train on.")
        sys.exit(1)

    print(f"\n       Sources merged: {', '.join(_sources) or 'none'}")
    print(f"       train={len(dataset_dict['train'])}  "
          f"validation={len(dataset_dict['validation'])}  "
          f"test={len(dataset_dict['test'])}")

    # Show exactly how each source category was mapped, so a field silently
    # falling through to O is visible rather than discovered via a bad F1.
    report_category_mapping()

    label2id, id2label = build_label_maps(dataset_dict)

    # B3: make schema growth obvious at training start. The previous 4-entity /
    # 9-label schema forced heuristics to reconstruct quantity, unit price,
    # subtotal and tax; CORD supplies them as learned fields.
    _entities = sorted({lbl.split("-", 1)[1] for lbl in label2id if lbl != "O"})
    print(f"       Label schema: {len(label2id)} labels over {len(_entities)} entities")
    print(f"       Entities: {_entities}")
    print(f"       Labels:   {sorted(label2id.keys())}")
    if len(label2id) <= 9:
        print("       [WARN] Label set is still <= 9 — the old collapsed schema. "
              "Check that the intended dataset source actually loaded.")
    print()

    # --- Encode with augmentation ---
    print("[2/5] Encoding dataset (with augmentation on train split)...")
    encoded_dataset, processor = prepare_for_layoutlm_with_augmentation(
        dataset_dict=dataset_dict,
        label2id=label2id,
        processor_name=args.base_model,
        max_length=args.max_length,
        map_batch_size=args.map_batch_size,
        bbox_jitter=args.bbox_jitter,
        text_noise_prob=args.text_noise_prob,
        augment_train=not args.no_augmentation,
    )

    # --- Class weights ---
    class_weights = None
    if not args.no_class_weights:
        print("[3/5] Computing class weights...")
        # Counted from the RAW split (see compute_class_weights docstring):
        # the encoded train split is now lazy/augmented via with_transform.
        class_weights = compute_class_weights(
            dataset_dict["train"],
            label2id,
            smoothing=args.class_weight_smoothing,
        )
    else:
        print("[3/5] Class weighting disabled.")

    # --- Model ---
    print("[4/5] Loading model...")
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("LayoutLMv3Processor tokenizer is unavailable.")

    # See collate_encoded: the stock token-classification collator cannot pad
    # LayoutLMv3's pixel_values, and no padding is required in the first place.
    collator = collate_encoded
    compute_metrics = build_compute_metrics(id2label)

    # --- Training Arguments ---
    effective_batch = args.train_batch_size * args.gradient_accumulation_steps
    print(f"\n[config] Effective batch size: {args.train_batch_size} * {args.gradient_accumulation_steps} = {effective_batch}")
    print(f"[config] Learning rate: {args.learning_rate}")
    print(f"[config] Weight decay: {args.weight_decay}")
    print(f"[config] Max epochs: {args.epochs} (early stopping patience={args.early_stopping_patience})")
    print(f"[config] fp16: {use_fp16}")
    print(f"[config] Augmentation: {'ON' if not args.no_augmentation else 'OFF'}")
    print(f"[config] LR scheduler: cosine_with_restarts\n")

    training_args = TrainingArguments(
        output_dir=args.output_dir,

        # Evaluation & saving — must align for EarlyStoppingCallback
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=3,

        # Hyperparameters
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        # T-3: label smoothing is deliberately NOT set here. This argument is
        # only read by the stock Trainer.compute_loss, which WeightedLossTrainer
        # overrides — setting it would be inert now and would silently
        # double-apply if the override were ever removed. The real value is
        # passed to WeightedLossTrainer(label_smoothing=...) below.

        # LR scheduler — cosine with restarts fights overfitting by
        # periodically resetting the LR, allowing the model to escape
        # sharp local minima that memorize the training distribution.
        lr_scheduler_type="cosine_with_restarts",

        # Required by the T-2 with_transform train split. Trainer inspects
        # dataset.column_names to drop columns the model's forward() doesn't
        # accept — but a with_transform dataset is lazy, so its column_names
        # are still the RAW ones (image_path/tokens/bboxes/ner_tags). Trainer
        # would conclude no column matches and raise. The transform already
        # emits only model inputs, so disabling the filter is safe.
        remove_unused_columns=False,

        # GPU acceleration
        fp16=use_fp16,
        dataloader_pin_memory=(device_type == "cuda"),
        # num_workers=0 on Windows — multiprocessing with CUDA causes deadlocks.
        # EasyOCR / PIL + CUDA context cannot be forked safely on Windows.
        dataloader_num_workers=0,

        # Logging
        logging_steps=20,
        logging_first_step=True,
        seed=args.seed,
        report_to="none",
    )

    # --- Trainer with class weights + early stopping ---
    print("[5/5] Starting training...")
    callbacks = [
        EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience),
    ]

    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,   # T-3: applied in compute_loss
        model=model,
        args=training_args,
        train_dataset=encoded_dataset["train"],
        eval_dataset=encoded_dataset["validation"],
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    # --- Train ---
    trainer.train()

    # --- Final evaluation ---
    print("\n" + "=" * 60)
    print("  FINAL EVALUATION")
    print("=" * 60)

    print("\n--- Validation Set ---")
    val_metrics = trainer.evaluate(eval_dataset=cast(Any, encoded_dataset["validation"]))
    print(f"  F1: {val_metrics.get('eval_f1', 0):.4f}  |  "
          f"Precision: {val_metrics.get('eval_precision', 0):.4f}  |  "
          f"Recall: {val_metrics.get('eval_recall', 0):.4f}")

    test_metrics: Dict[str, Any] = {}
    test_split = encoded_dataset["test"]
    if len(test_split) > 0:
        print("\n--- Test Set ---")
        test_metrics = trainer.evaluate(eval_dataset=cast(Any, test_split))
        print(f"  F1: {test_metrics.get('eval_f1', 0):.4f}  |  "
              f"Precision: {test_metrics.get('eval_precision', 0):.4f}  |  "
              f"Recall: {test_metrics.get('eval_recall', 0):.4f}")

        # --- Generalization gap ---
        val_f1 = val_metrics.get("eval_f1", 0)
        test_f1 = test_metrics.get("eval_f1", 0)
        gap = val_f1 - test_f1
        print(f"\n  Generalization gap (val_F1 - test_F1): {gap:.4f}")
        if gap > 0.03:
            print("  [!] Gap > 3% - model may still be overfitting.")
        elif gap < 0.01:
            print("  [OK] Gap < 1% - excellent generalization!")
        else:
            print("  [OK] Gap is acceptable (1-3%).")
    else:
        print("\n--- Test Set ---")
        print("  (skipped — no test samples in Kaggle-only mode)")

    # --- Save ---
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))

    with open(output_dir / "label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=True, indent=2)
    with open(output_dir / "id2label.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=True, indent=2)

    all_metrics = {
        "validation": val_metrics,
        "test": test_metrics,
        "config": {
            # T-5: these are different quantities. global_step counts optimizer
            # steps (batches / gradient_accumulation_steps); epoch counts passes
            # over the data. Recording global_step as "epochs_trained" made the
            # previous run look like 12 epochs when it was 6.
            "epochs_trained": trainer.state.epoch,
            "optimizer_steps": trainer.state.global_step,
            # Recorded so a checkpoint's seed is recoverable from its metrics
            # rather than only from its directory name.
            "seed": args.seed,
            "label_smoothing": args.label_smoothing,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "bbox_jitter": args.bbox_jitter,
            "text_noise_prob": args.text_noise_prob,
            "augmentation": not args.no_augmentation,
            "class_weights": not args.no_class_weights,
            "fp16": use_fp16,
            "effective_batch_size": effective_batch,
            "lr_scheduler": "cosine_with_restarts",
            "early_stopping_patience": args.early_stopping_patience,
        },
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=True, indent=2)

    print(f"\nTraining complete. Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
