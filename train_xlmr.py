# ===== TRAINING SCRIPT: the same training code as this notebook, saved as a .py file =====
"""Train XLM-R: C1 (frozen), C2 (fine-tuned), C2B (class weights).

Usage: python train_xlmr.py
       (reads train.csv and val.csv from GitHub, saves results in ./XLM_R)
       python train_xlmr.py --train train.csv --val val.csv --output_dir XLM_R
       (uses local files instead)
Needs: transformers<5, accelerate, scikit-learn, joblib, pandas, torch
"""

# ===== IMPORTS AND DEVICE: picks GPU if there is one, otherwise CPU =====
import argparse, gc, json, platform, time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

USE_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_GPU else "cpu")
DEVICE_NAME = torch.cuda.get_device_name(0) if USE_GPU else "CPU"
print("Running on:", DEVICE_NAME)

# ===== SETTINGS: shared by all runs =====
MODEL_NAME = "FacebookAI/xlm-roberta-base"
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
SEED = 42
MAX_LENGTH = 128
EPOCHS = 3
LEARNING_RATES = [1e-5, 2e-5, 3e-5]
BATCH_SIZE = 16          # used for C1 and validation
BATCH_SIZES = [8, 16]    # tried when training C2 and C2B
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
C1_MAX_ITER = 5000

# ===== PATHS: data is read from GitHub unless local files are given =====
DATA_URL = "https://raw.githubusercontent.com/cy032244/KD04403_NLP_Group8/main/data"  # folder with train.csv and val.csv
parser = argparse.ArgumentParser()
parser.add_argument("--data_url", default=DATA_URL)   # folder that holds train.csv and val.csv
parser.add_argument("--train", default=None)          # optional: a local train.csv instead
parser.add_argument("--val", default=None)            # optional: a local val.csv instead
parser.add_argument("--output_dir", default="XLM_R")
args = parser.parse_args()
OUTPUT_DIR = Path(args.output_dir)
train_df = pd.read_csv(args.train or f"{args.data_url}/train.csv")
val_df = pd.read_csv(args.val or f"{args.data_url}/val.csv")

# ===== DATA CHECKS: columns, labels, and no post shared between train and val =====
for name, df in [("train", train_df), ("val", val_df)]:
    missing = {"text", "label", "lang_id", "sarcasm", "post_id"} - set(df.columns)
    assert not missing, f"{name}: missing columns {missing}"
    assert not df[["text", "label", "post_id"]].isna().any().any(), f"{name}: empty values"
    labels = (df["label"].astype(str).str.strip().str.lower()
              .replace({"0": "negative", "1": "neutral", "2": "positive"}))
    assert set(labels) == set(LABEL2ID), f"{name}: unexpected labels {sorted(set(labels))}"
    df["label"] = labels.map(LABEL2ID).astype(int)
    df["text"] = df["text"].astype(str)
    print(name, len(df), "rows", df["label"].value_counts().sort_index().rename(ID2LABEL).to_dict())

shared_posts = set(train_df["post_id"]) & set(val_df["post_id"])
assert not shared_posts, f"{len(shared_posts)} posts are in both train and val. Tell M1."
# Saved results belong to this data. If M1 changes the files, use a new OUTPUT_DIR.
assert (len(train_df), len(val_df)) == (6878, 981), "Data changed: use a new OUTPUT_DIR and update this line."

# ===== TOKENISER AND SHARED FUNCTIONS: used by C1, C2 and C2B =====
RUNS_DIR = OUTPUT_DIR / "runs"
C1_DIR = OUTPUT_DIR / "C1_Frozen"
MODEL_DIRS = {"C2": OUTPUT_DIR / "C2_Finetuned", "C2B": OUTPUT_DIR / "C2B_ClassWeighted"}
for folder in [RUNS_DIR, C1_DIR, *MODEL_DIRS.values()]:
    folder.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def encode(df):
    enc = tokenizer(df["text"].tolist(), truncation=True, max_length=MAX_LENGTH)
    return [{"input_ids": i, "attention_mask": m, "labels": int(y)}
            for i, m, y in zip(enc["input_ids"], enc["attention_mask"], df["label"])]

def collate(rows):
    return tokenizer.pad(rows, return_tensors="pt")

train_data = encode(train_df)
val_loader = DataLoader(encode(val_df), batch_size=BATCH_SIZE, collate_fn=collate)
y_val = val_df["label"].to_numpy()

def get_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    result = {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1.mean())}
    for i in range(3):
        result.update({f"{ID2LABEL[i]}_precision": float(precision[i]),
                       f"{ID2LABEL[i]}_recall": float(recall[i]),
                       f"{ID2LABEL[i]}_f1": float(f1[i])})
    return result

@torch.inference_mode()
def predict_ids(model):
    model.eval()
    preds = []
    for batch in val_loader:
        batch.pop("labels")
        with torch.autocast(DEVICE.type, enabled=USE_GPU):
            logits = model(**batch.to(DEVICE)).logits
        preds.extend(logits.argmax(-1).cpu().tolist())
    return np.array(preds)

def free_memory():
    gc.collect()
    if USE_GPU:
        torch.cuda.empty_cache()

def peak_gpu_gib():
    return torch.cuda.max_memory_allocated() / 1024**3 if USE_GPU else None

# ===== C1: frozen XLM-R (no fine-tuning) + logistic regression =====
@torch.inference_mode()
def embed(encoder, texts):
    chunks = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(texts[start:start + BATCH_SIZE], truncation=True, max_length=MAX_LENGTH,
                          padding=True, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=USE_GPU):
            hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        chunks.append(((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
    return np.concatenate(chunks)

set_seed(SEED)
encoder = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
c1_file, c1_info = C1_DIR / "logistic_regression.joblib", C1_DIR / "compute.json"
saved = json.loads(c1_info.read_text()) if c1_info.exists() else {}

if c1_file.exists() and saved.get("max_iter") == C1_MAX_ITER:
    print("C1 already trained, loading it")
    logreg = joblib.load(c1_file)
else:
    if USE_GPU:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    logreg = LogisticRegression(C=1.0, max_iter=C1_MAX_ITER, random_state=SEED)
    logreg.fit(embed(encoder, train_df["text"].tolist()), train_df["label"])
    saved = {"max_iter": C1_MAX_ITER, "converged": bool(logreg.n_iter_.max() < C1_MAX_ITER),
             "training_seconds": time.perf_counter() - start, "peak_gpu_gib": peak_gpu_gib(),
             "trainable_parameters": int(logreg.coef_.size + logreg.intercept_.size),
             "device": DEVICE_NAME}
    joblib.dump(logreg, c1_file)
    tokenizer.save_pretrained(C1_DIR)
    c1_info.write_text(json.dumps(saved, indent=2))

c1_preds = logreg.predict(embed(encoder, val_df["text"].tolist()))
print("C1 converged:", saved["converged"], "| validation macro-F1:", f'{get_metrics(y_val, c1_preds)["macro_f1"] * 100:.2f}%')
del encoder
free_memory()

# ===== TRAINING FUNCTION: one full fine-tuning run (C2 or C2B) =====
class_weights = torch.tensor(
    compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=train_df["label"]),
    dtype=torch.float32, device=DEVICE)
print("Class weights (C2B only):", class_weights.tolist())

@torch.inference_mode()
def val_loss_of(model, weights):
    """Average loss on the validation set (same loss as training, so the curves are comparable)."""
    model.eval()
    losses = []
    for batch in val_loader:
        batch = batch.to(DEVICE)
        labels = batch.pop("labels")
        with torch.autocast(DEVICE.type, enabled=USE_GPU):
            logits = model(**batch).logits
        losses.append(F.cross_entropy(logits.float(), labels, weight=weights).item())
    return float(np.mean(losses))

def run_id_of(config, lr, bs):
    return f"{config}_lr{lr:.0e}_bs{bs}"

def train_run(config, lr, bs, weights):
    run_id, model_dir = run_id_of(config, lr, bs), MODEL_DIRS[config]
    run_file, best_file = RUNS_DIR / f"{run_id}.json", model_dir / "best.json"
    if run_file.exists() and best_file.exists():
        print(run_id, "already done, skipping")
        return

    set_seed(SEED)
    loader = DataLoader(train_data, batch_size=bs, shuffle=True, collate_fn=collate,                        generator=torch.Generator().manual_seed(SEED))
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * WARMUP_RATIO), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_GPU)
    if USE_GPU:
        torch.cuda.reset_peak_memory_stats()
    history, train_seconds = [], 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total_loss = time.perf_counter(), 0.0
        for batch in loader:
            batch = batch.to(DEVICE)
            labels = batch.pop("labels")
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, enabled=USE_GPU):
                logits = model(**batch).logits
                loss = F.cross_entropy(logits.float(), labels, weight=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            total_loss += loss.item()
        train_seconds += time.perf_counter() - start

        val_loss = val_loss_of(model, weights)
        row = {"epoch": epoch, "train_loss": total_loss / len(loader), "val_loss": val_loss,
               **get_metrics(y_val, predict_ids(model))}
        history.append(row)
        print(run_id, f"epoch {epoch}: train loss {row['train_loss']:.4f}, "
                      f"val loss {row['val_loss']:.4f}, macro-F1 {row['macro_f1']:.4f}")

        best_f1 = json.loads(best_file.read_text())["macro_f1"] if best_file.exists() else -1
        if row["macro_f1"] > best_f1:
            best_file.unlink(missing_ok=True)
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            best_file.write_text(json.dumps({"run_id": run_id, "learning_rate": lr,
                                             "batch_size": bs, **row}, indent=2))

    run_file.write_text(json.dumps({
        "run_id": run_id, "configuration": config, "learning_rate": lr, "batch_size": bs,
        "training_seconds": train_seconds, "peak_gpu_gib": peak_gpu_gib(),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": DEVICE_NAME, "history": history}, indent=2))
    del model, optimizer, scheduler, loader
    free_memory()

# ===== C2 AND C2B: fine-tune without and with class weights (3 learning rates each) =====
for config, weights in [("C2", None), ("C2B", class_weights)]:
    for bs in BATCH_SIZES:
        for lr in LEARNING_RATES:
            train_run(config, lr, bs, weights)

# ===== VALIDATION RESULTS: compare C1, C2, C2B and choose C2 or C2B =====
predictions = {"C1": c1_preds}
summary = [{"configuration": "C1", **get_metrics(y_val, c1_preds)}]

for config, model_dir in MODEL_DIRS.items():
    best = json.loads((model_dir / "best.json").read_text())
    assert best["batch_size"] in BATCH_SIZES, f"{config}: unexpected batch size"
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    predictions[config] = predict_ids(model)
    summary.append({"configuration": config, **get_metrics(y_val, predictions[config]),
                    "learning_rate": best["learning_rate"], "batch_size": best["batch_size"],
                    "best_epoch": best["epoch"]})
    del model
    free_memory()

summary = pd.DataFrame(summary)
# Show learning rates as 2e-05 (rounding to 4 decimals would print 0.0)
summary["learning_rate"] = summary["learning_rate"].map(lambda x: "-" if pd.isna(x) else f"{x:.0e}")
summary["batch_size"] = summary["batch_size"].map(lambda x: "-" if pd.isna(x) else str(int(x)))
summary.to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)
def as_percent(table):
    table = table.copy()
    for col in table.columns:
        if col.endswith(("accuracy", "f1", "precision", "recall")):
            table[col] = table[col].map(lambda x: f"{x * 100:.2f}")
    return table

print(as_percent(summary).T.to_string(header=False))

for config, preds in predictions.items():
    matrix = pd.DataFrame(confusion_matrix(y_val, preds, labels=[0, 1, 2]),
                          index=[f"actual_{name}" for name in LABEL2ID],
                          columns=[f"predicted_{name}" for name in LABEL2ID])
    matrix.to_csv(OUTPUT_DIR / f"{config}_confusion_matrix.csv")
    print(f"\n{config} (rows = true, columns = predicted)\n{matrix}")

fine_tuned = summary[summary["configuration"] != "C1"]
BEST_CONFIG = fine_tuned.loc[fine_tuned["macro_f1"].idxmax(), "configuration"]

print("\nChosen by validation macro-F1:", BEST_CONFIG)

# ===== TRAINING NOTES: for M4, and for report sections 4.3 and 5.1 =====
runs = [json.loads((RUNS_DIR / f"{run_id_of(c, lr, bs)}.json").read_text())
        for c in MODEL_DIRS for bs in BATCH_SIZES for lr in LEARNING_RATES]
history = pd.DataFrame([{"run_id": r["run_id"], **h} for r in runs for h in r["history"]])
history.to_csv(OUTPUT_DIR / "all_runs_history.csv", index=False)
costs = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in runs])
costs.to_csv(OUTPUT_DIR / "compute_costs.csv", index=False)

def size_mb(folder):
    return round(sum(f.stat().st_size for f in folder.iterdir() if f.is_file()) / 1024**2, 1)

c2_config = json.loads((MODEL_DIRS["C2"] / "config.json").read_text())
notes = f"""XLM-R training notes (Member 2)
Model: {MODEL_NAME}
Data: {len(train_df)} train rows, {len(val_df)} validation rows. test.csv not used.
Seed {SEED}, max length {MAX_LENGTH}, epochs {EPOCHS}, batch size {BATCH_SIZES}
Learning rates {LEARNING_RATES}, weight decay {WEIGHT_DECAY}, warmup {WARMUP_RATIO}
Optimizer AdamW, gradient clipping 1.0, best epoch chosen by validation macro-F1
C1: frozen encoder, mean pooling, logistic regression (C=1.0, max_iter={C1_MAX_ITER})
C2B class weights (negative, neutral, positive): {[round(w, 4) for w in class_weights.tolist()]}
Chosen fine-tuned model: {BEST_CONFIG}

VALIDATION RESULTS
{as_percent(summary).T.to_string(header=False)}

C1 COST
{json.dumps(saved, indent=2)}

C2 AND C2B COST PER RUN
{costs.drop(columns="configuration").to_string(index=False)}

LOSS AND SCORE PER EPOCH
{as_percent(history)[["run_id", "epoch", "train_loss", "val_loss", "macro_f1"]].round(4).to_string(index=False)}

SAVED FOLDER SIZE (MB): C1 {size_mb(C1_DIR)} (classifier only, also needs the base model), C2 {size_mb(MODEL_DIRS["C2"])}, C2B {size_mb(MODEL_DIRS["C2B"])}
VERSIONS (this session): Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}, scikit-learn {sklearn.__version__}
transformers version saved with the C2 model: {c2_config.get("transformers_version", "not recorded")}
"""
(OUTPUT_DIR / "training_notes.txt").write_text(notes)
print(notes)

# ===== LOSS CURVES: training vs validation loss for every run =====
combos = [(c, bs) for c in MODEL_DIRS for bs in BATCH_SIZES]
fig, axes = plt.subplots(len(combos), len(LEARNING_RATES),
                         figsize=(4.2 * len(LEARNING_RATES), 3.0 * len(combos)),
                         sharex=True, squeeze=False)
for row, (config, bs) in enumerate(combos):
    for col, lr in enumerate(LEARNING_RATES):
        run = json.loads((RUNS_DIR / f"{run_id_of(config, lr, bs)}.json").read_text())
        epochs = [h["epoch"] for h in run["history"]]
        ax = axes[row][col]
        ax.plot(epochs, [h["train_loss"] for h in run["history"]], marker="o", color="#2a6fbb", label="Training")
        ax.plot(epochs, [h["val_loss"] for h in run["history"]], marker="s", linestyle="--", color="#c8591a", label="Validation")
        ax.set_title(f"{config}, batch {bs}, learning rate {lr:.0e}", fontsize=9)
        ax.set(xticks=epochs)
        ax.grid(alpha=0.3)
    axes[row][0].set_ylabel("Loss")
for ax in axes[-1]:
    ax.set_xlabel("Epoch")
axes[0][0].legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "loss_xlmr.png", dpi=200)
plt.close()
