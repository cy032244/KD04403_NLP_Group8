# ===== PREDICTION SCRIPT: for M3 (demo) and M4 (evaluation) =====
"""Label new sentences with a saved XLM-R model (C1, C2 or C2B)."""
from pathlib import Path
import joblib
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

LABELS = {0: "negative", 1: "neutral", 2: "positive"}
FOLDERS = {"C1": "C1_Frozen", "C2": "C2_Finetuned", "C2B": "C2B_ClassWeighted"}

class XLMRPredictor:
    def __init__(self, output_dir, device=None):
        self.output_dir = Path(output_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.config = None

    def _load(self, config):
        if config == self.config:
            return
        folder = self.output_dir / FOLDERS[config]
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        if config == "C1":
            self.classifier = joblib.load(folder / "logistic_regression.joblib")
            model = AutoModel.from_pretrained("FacebookAI/xlm-roberta-base")
        else:
            model = AutoModelForSequenceClassification.from_pretrained(folder)
        self.model = model.to(self.device).eval()
        self.config = config

    @torch.inference_mode()
    def predict(self, texts, configuration="C2", batch_size=16):
        texts = [texts] if isinstance(texts, str) else [str(t) for t in texts]
        config = configuration.upper()
        self._load(config)
        ids = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], truncation=True, max_length=128,
                                   padding=True, return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                output = self.model(**batch)
            if config == "C1":
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1)
                ids.extend(self.classifier.predict(pooled.float().cpu().numpy()).tolist())
            else:
                ids.extend(output.logits.argmax(-1).cpu().tolist())
        return [{"text": t, "label_id": int(i), "sentiment": LABELS[int(i)]} for t, i in zip(texts, ids)]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--configuration", choices=list(FOLDERS), default="C2")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    print(XLMRPredictor(args.output_dir).predict(args.text, args.configuration))
