"""Qwen: C3 (zero-shot) and C4 (LoRA). Same code as 03_train_qwen.ipynb.

Usage: python train_qwen.py --output_dir QWEN      (--quick_test runs a small sample)
Needs: predict_qwen.py in the same folder, a GPU, transformers<5, peft, accelerate, scikit-learn, pandas, matplotlib
"""
import argparse
# ===== IMPORTS AND DEVICE =====
import gc, json, math, platform, sys, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", module="huggingface_hub")
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, set_seed

sys.modules.pop("predict_qwen", None)
from predict_qwen import (END_TOKEN, ID2LABEL, LABEL2ID, MAX_LENGTH, MAX_NEW_TOKENS, MODEL_NAME, SYSTEM_PROMPT,
                          USER_PROMPT, QwenPredictor, build_prompt, generate_answers, load_model,
                          load_tokenizer, parse_label)

assert torch.cuda.is_available(), "GPU not found. Select Runtime > Change runtime type > T4 GPU."
transformers.logging.set_verbosity_error()
DEVICE = torch.device("cuda")
DEVICE_NAME = torch.cuda.get_device_name(0)
print("Device:", DEVICE_NAME)

# ===== SETTINGS =====
SEED = 42
EPOCHS = 3
LEARNING_RATES = [1e-4, 2e-4, 3e-4]   # tuned on the validation set
BATCH_SIZE = 16
COMMENTS_AT_ONCE = 8   # gradient accumulation: 8 x 2 = 16
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
# LoRA
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# ===== DATA AND OUTPUT =====
DATA_URL = "https://raw.githubusercontent.com/cy032244/KD04403_NLP_Group8/main/data"
parser = argparse.ArgumentParser()
parser.add_argument("--train", default=f"{DATA_URL}/train.csv")
parser.add_argument("--val", default=f"{DATA_URL}/val.csv")
parser.add_argument("--output_dir", default="QWEN")
parser.add_argument("--quick_test", action="store_true")
args = parser.parse_args()
QUICK_TEST = args.quick_test
OUTPUT_DIR = Path(args.output_dir)
train_df = pd.read_csv(args.train)
val_df = pd.read_csv(args.val)

# ===== DATA CHECKS =====
for name, df in [("train", train_df), ("val", val_df)]:
    missing = {"text", "label", "lang_id", "sarcasm", "post_id"} - set(df.columns)
    assert not missing, f"{name}: missing columns {missing}"
    assert not df[["text", "label", "post_id"]].isna().any().any(), f"{name}: empty values"
    assert set(df["label"]) == set(LABEL2ID), f"{name}: unexpected labels {sorted(set(df['label']))}"
    df["label"] = df["label"].map(LABEL2ID).astype(int)
    print(name, len(df), "rows", df["label"].value_counts().sort_index().rename(ID2LABEL).to_dict())
assert not set(train_df["post_id"]) & set(val_df["post_id"]), "Train and validation share the same posts."
assert (len(train_df), len(val_df)) == (6878, 981), "Unexpected number of rows."

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
if QUICK_TEST:
    rows = train_df["text"].str.len().nlargest(64).index   # longest comments
    train_df, val_df = train_df.loc[rows], val_df.head(48)
    EPOCHS, LEARNING_RATES = 1, LEARNING_RATES[:1]
    print(f"\nQuick test: {len(train_df)} training rows, {len(val_df)} validation rows")

# Save the settings and check that they match any saved results
settings = {"model": MODEL_NAME, "seed": SEED, "epochs": EPOCHS, "learning_rates": LEARNING_RATES,
            "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY, "warmup": WARMUP_RATIO,
            "lora": [LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_LAYERS],
            "max_length": MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
            "system_prompt": SYSTEM_PROMPT, "user_prompt": USER_PROMPT, "rows": [len(train_df), len(val_df)]}
settings_file = OUTPUT_DIR / "settings.json"
if settings_file.exists():
    assert json.loads(settings_file.read_text(encoding="utf-8")) == settings, \
        f"Settings differ from the saved results in {OUTPUT_DIR}."
settings_file.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

# ===== SHARED FUNCTIONS =====
y_val = val_df["label"].to_numpy()

def get_metrics(y_true, y_pred):
    """Accuracy, macro-F1 and per-class scores. Invalid answers (-1) count as wrong."""
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    result = {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1.mean()),
              "invalid_rate": float((np.asarray(y_pred) == -1).mean())}
    for i in range(3):
        result.update({f"{ID2LABEL[i]}_precision": float(precision[i]),
                       f"{ID2LABEL[i]}_recall": float(recall[i]),
                       f"{ID2LABEL[i]}_f1": float(f1[i])})
    return result

def free_memory():
    gc.collect()
    torch.cuda.empty_cache()

def peak_gpu_gib():
    return torch.cuda.max_memory_allocated() / 1024**3

def run_validation(predictor, config):
    """Predict the validation set and save the answers, scores and speed."""
    predictor.predict(val_df["text"].tolist()[:2], config)   # warm-up
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows = predictor.predict(val_df["text"].tolist(), config)
    seconds = time.perf_counter() - start
    table = val_df.assign(raw_text=[r["raw_text"] for r in rows], pred=[r["label_id"] for r in rows])
    table.to_csv(OUTPUT_DIR / f"val_predictions_{config}.csv", index=False, encoding="utf-8-sig")
    result = {"configuration": config, **get_metrics(y_val, table["pred"]),
              "comments_per_second": len(rows) / seconds, "inference_peak_gpu_gib": peak_gpu_gib()}
    (OUTPUT_DIR / f"val_result_{config}.json").write_text(json.dumps(result, indent=2))
    return result

def load_result(config):
    file = OUTPUT_DIR / f"val_result_{config}.json"
    return json.loads(file.read_text()) if file.exists() else None

# Parser check
for answer, expected in [("Negative", 0), ("neutral.", 1), ("Sentimen: positif", 2), ("positive or negative", -1), ("marah", -1)]:
    assert parse_label(answer) == expected, answer
print("Parser check passed")

# ===== C3: ZERO-SHOT BASELINE =====
if load_result("C3"):
    print("C3: loaded saved results")
else:
    predictor = QwenPredictor(OUTPUT_DIR)
    print("Prompt:\n" + build_prompt(predictor.tokenizer, val_df["text"].iloc[0]) + "\n")
    run_validation(predictor, "C3")
    del predictor
    free_memory()

r = load_result("C3")
print(f"C3: macro-F1 {r['macro_f1'] * 100:.2f}%, accuracy {r['accuracy'] * 100:.2f}%, invalid {r['invalid_rate'] * 100:.2f}%")
answers = pd.read_csv(OUTPUT_DIR / "val_predictions_C3.csv", keep_default_na=False)["raw_text"]
print("Most common answers:", answers.value_counts().head(8).to_dict())

# ===== TRAINING DATA: PROMPT + LABEL =====
tokenizer = load_tokenizer()

def encode(df):
    rows = []
    for text, label in zip(df["text"], df["label"]):
        prompt = tokenizer(build_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
        answer = tokenizer(ID2LABEL[label] + END_TOKEN, add_special_tokens=False)["input_ids"]
        rows.append({"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer})   # -100: ignored in the loss
    return rows

def collate(rows):
    longest = max(len(r["input_ids"]) for r in rows)
    def pad(key, value):
        return torch.tensor([r[key] + [value] * (longest - len(r[key])) for r in rows])
    mask = torch.tensor([[1] * len(r["input_ids"]) + [0] * (longest - len(r["input_ids"])) for r in rows])
    return {"input_ids": pad("input_ids", tokenizer.pad_token_id), "attention_mask": mask, "labels": pad("labels", -100)}

train_data, val_data = encode(train_df), encode(val_df)
val_prompts = [build_prompt(tokenizer, t) for t in val_df["text"]]
longest = max(len(r["input_ids"]) for r in train_data + val_data)
print(f"Longest input: {longest} tokens (limit {MAX_LENGTH})")

# ===== LORA TRAINING FUNCTION =====
RUNS_DIR, ADAPTER_DIR = OUTPUT_DIR / "runs", OUTPUT_DIR / "C4_LoRA"
RUNS_DIR.mkdir(exist_ok=True)
ADAPTER_DIR.mkdir(exist_ok=True)
best_file = OUTPUT_DIR / "best_C4.json"

def answer_loss(model, batch):
    """Cross-entropy loss on the label tokens."""
    batch = {k: v.to(DEVICE) for k, v in batch.items()}
    base = model.get_base_model()
    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                        use_cache=False).last_hidden_state[:, :-1]
    targets = batch["labels"][:, 1:]
    keep = targets != -100
    return F.cross_entropy(base.lm_head(hidden[keep]).float(), targets[keep])

def train_run(lr):
    run_id = f"C4_lr{lr:.0e}_bs{BATCH_SIZE}"
    run_file = RUNS_DIR / f"{run_id}.json"
    if run_file.exists():
        print(f"{run_id}: loaded saved results")
        return

    set_seed(SEED)
    base = load_model(tokenizer, DEVICE)
    use_amp = base.dtype == torch.float16
    # Gradient accumulation
    part = COMMENTS_AT_ONCE if use_amp else min(COMMENTS_AT_ONCE, 4)
    parts = BATCH_SIZE // part
    model = get_peft_model(base, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                            target_modules=LORA_LAYERS, task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    loader = DataLoader(train_data, batch_size=part, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_data, batch_size=part, collate_fn=collate)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=WEIGHT_DECAY)
    steps = math.ceil(len(loader) / parts) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * WARMUP_RATIO), steps)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=use_amp)
    torch.cuda.reset_peak_memory_stats()
    history, train_seconds = [], 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total_loss = time.perf_counter(), 0.0
        for i, batch in enumerate(loader, 1):
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                loss = answer_loss(model, batch)
            scaler.scale(loss / parts).backward()
            total_loss += loss.item()
            if i % parts == 0 or i == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad()
            if epoch == 1 and i == 50:
                minutes = (time.perf_counter() - start) / 50 * len(loader) / 60
                print(f"{run_id}: estimated {minutes:.0f} min per epoch, {EPOCHS} epochs")
        train_seconds += time.perf_counter() - start
        assert math.isfinite(total_loss), "Training loss is not finite."

        model.eval()
        with torch.inference_mode(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
            val_loss = float(np.mean([answer_loss(model, b).item() for b in val_loader]))
        preds = [parse_label(a) for a in generate_answers(model, tokenizer, val_prompts)]
        row = {"epoch": epoch, "train_loss": total_loss / len(loader), "val_loss": val_loss, **get_metrics(y_val, preds)}
        history.append(row)
        print(f"{run_id} epoch {epoch}: train loss {row['train_loss']:.4f}, val loss {val_loss:.4f}, "
              f"macro-F1 {row['macro_f1'] * 100:.2f}%, invalid {row['invalid_rate'] * 100:.2f}%")

        # Save the best adapter across all runs and epochs
        best_f1 = json.loads(best_file.read_text())["macro_f1"] if best_file.exists() else -1
        if row["macro_f1"] > best_f1:
            best_file.unlink(missing_ok=True)
            model.save_pretrained(str(ADAPTER_DIR))
            best_file.write_text(json.dumps({"run_id": run_id, "learning_rate": lr, **row}, indent=2))
            (OUTPUT_DIR / "val_result_C4.json").unlink(missing_ok=True)

    run_file.write_text(json.dumps({
        "run_id": run_id, "learning_rate": lr, "batch_size": BATCH_SIZE, "comments_at_once": part, "training_seconds": train_seconds,
        "training_peak_gpu_gib": peak_gpu_gib(), "trainable_parameters": sum(p.numel() for p in trainable),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "precision": str(base.dtype), "device": DEVICE_NAME, "history": history}, indent=2))
    del model, base, trainable, optimizer, scheduler, loader
    free_memory()

# ===== C4: LORA FINE-TUNING =====
for lr in LEARNING_RATES:
    train_run(lr)

best = json.loads(best_file.read_text())
if not load_result("C4"):
    predictor = QwenPredictor(OUTPUT_DIR)
    run_validation(predictor, "C4")
    del predictor
    free_memory()

c4 = load_result("C4")
print(f"Best run: {best['run_id']}, epoch {best['epoch']}")
print(f"C4: macro-F1 {c4['macro_f1'] * 100:.2f}%, accuracy {c4['accuracy'] * 100:.2f}%, invalid {c4['invalid_rate'] * 100:.2f}%")
assert abs(best["macro_f1"] - c4["macro_f1"]) < 0.01, "Saved adapter does not match the training result."

# ===== VALIDATION RESULTS =====
summary = pd.DataFrame([load_result(c) for c in ["C3", "C4"]])
summary.to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)

def as_percent(table):
    table = table.copy()
    for col in table.columns:
        if col.endswith(("accuracy", "f1", "precision", "recall", "invalid_rate")):
            table[col] = table[col].map(lambda x: f"{x * 100:.2f}")
    return table

print(as_percent(summary).round(2).T.to_string(header=False))
for config in summary["configuration"]:
    preds = pd.read_csv(OUTPUT_DIR / f"val_predictions_{config}.csv")["pred"]
    names = [*LABEL2ID, "invalid"]
    matrix = pd.DataFrame(confusion_matrix(y_val, preds, labels=[0, 1, 2, -1]), index=names, columns=names).drop("invalid")
    matrix.to_csv(OUTPUT_DIR / f"{config}_confusion_matrix.csv")
    print(f"\n{config} (rows = true, columns = predicted)\n{matrix}")

always_negative = get_metrics(y_val, np.zeros(len(y_val), dtype=int))
print(f"\nMajority-class baseline (always negative): accuracy {always_negative['accuracy'] * 100:.2f}%, "
      f"macro-F1 {always_negative['macro_f1'] * 100:.2f}%")
print("Macro-F1 gain (C4 - C3):", f"{(summary['macro_f1'][1] - summary['macro_f1'][0]) * 100:.2f} points")

runs = [json.loads((RUNS_DIR / f"C4_lr{lr:.0e}_bs{BATCH_SIZE}.json").read_text()) for lr in LEARNING_RATES]
fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.4), sharey=True, squeeze=False)
for ax, run in zip(axes[0], runs):
    epochs = [h["epoch"] for h in run["history"]]
    ax.plot(epochs, [h["train_loss"] for h in run["history"]], marker="o", color="#2a6fbb", label="Training")
    ax.plot(epochs, [h["val_loss"] for h in run["history"]], marker="s", linestyle="--", color="#c8591a", label="Validation")
    ax.set(title=f"Learning rate {run['learning_rate']:.0e}", xlabel="Epoch", xticks=epochs)
    ax.grid(alpha=0.3)
axes[0][0].set_ylabel("Loss")
axes[0][0].legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "loss_qwen.png", dpi=200)
plt.close()

# ===== TRAINING NOTES =====
history = pd.DataFrame([{"run_id": r["run_id"], **h} for r in runs for h in r["history"]])
history.to_csv(OUTPUT_DIR / "all_runs_history.csv", index=False)
costs = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in runs])
costs["learning_rate"] = costs["learning_rate"].map(lambda x: f"{x:.0e}")
costs.to_csv(OUTPUT_DIR / "compute_costs.csv", index=False)
adapter_mb = sum(f.stat().st_size for f in ADAPTER_DIR.iterdir() if f.is_file()) / 1024**2

notes = f"""Qwen training notes{' (quick test)' if QUICK_TEST else ''}
Model: {MODEL_NAME}
Data: {len(train_df)} train rows, {len(val_df)} validation rows. test.csv not used.
Seed {SEED}, max input length {MAX_LENGTH} tokens (instructions + comment + label; longest in the data: {longest}), max answer length {MAX_NEW_TOKENS} tokens, greedy decoding
C3: zero-shot prompt, no training
C4: LoRA rank {LORA_RANK}, alpha {LORA_ALPHA}, dropout {LORA_DROPOUT}, layers {LORA_LAYERS}, same prompt as C3
Epochs {EPOCHS}, batch size {BATCH_SIZE} (gradient accumulation, {runs[0]['comments_at_once']} comments at once), learning rates {LEARNING_RATES}, weight decay {WEIGHT_DECAY}, warmup {WARMUP_RATIO}
Optimizer AdamW, gradient clipping 1.0, loss on the label tokens only, best epoch chosen by validation macro-F1
Chosen: {best['run_id']}, epoch {best['epoch']}. Adapter size {adapter_mb:.1f} MB
Invalid: the answer does not contain exactly one label. Counted as wrong.

SYSTEM PROMPT
{SYSTEM_PROMPT}
USER PROMPT
{USER_PROMPT}

VALIDATION RESULTS (scores in %)
{as_percent(summary).round(2).T.to_string(header=False)}

C4 COST PER RUN
{costs.round(2).T.to_string(header=False)}

LOSS AND SCORE PER EPOCH
{as_percent(history)[["run_id", "epoch", "train_loss", "val_loss", "macro_f1", "invalid_rate"]].round(4).to_string(index=False)}

VERSIONS: Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}
"""
(OUTPUT_DIR / "training_notes.txt").write_text(notes, encoding="utf-8")
print(notes)
