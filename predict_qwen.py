# ===== PREDICTION SCRIPT =====
"""Label comments with Qwen: C3 (zero-shot prompt) or C4 (same prompt + LoRA adapter).

from predict_qwen import QwenPredictor
QwenPredictor("QWEN").predict(["banjir lagi, teruk betul"], "C4")
"""
import re
from contextlib import nullcontext
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_NAME = "mesolitica/Malaysian-Qwen2.5-1.5B-Instruct"
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
CONFIGS = ["C3", "C4"]
MAX_LENGTH = 256       # tokens: instructions + comment + label
MAX_NEW_TOKENS = 16    # maximum answer length in tokens
END_TOKEN = "<|im_end|>"

SYSTEM_PROMPT = ("You are a sentiment classifier for Malaysian social media comments. "
                 "Comments can be in Malay, English or a mix of both, and can contain slang, "
                 "short forms and sarcasm.")
USER_PROMPT = ("Classify the sentiment of this comment as negative, neutral or positive. "
               "Answer with one word only.\n\nComment: {comment}")

# ----- Load tokenizer and model -----
def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    if tokenizer.chat_template is None:
        tokenizer.chat_template = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct").chat_template
    return tokenizer

def load_model(tokenizer, device):
    """Load in half precision on GPU, or in full precision if the output is not finite."""
    dtypes = [torch.float16, torch.float32] if device.type == "cuda" else [torch.float32]
    for dtype in dtypes:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device).eval()
        sample = tokenizer(build_prompt(tokenizer, "banjir lagi, teruk betul"), return_tensors="pt").to(device)
        with torch.inference_mode():
            works = bool(torch.isfinite(model(input_ids=sample["input_ids"]).logits).all())
        if works:
            break
        print(f"{dtype} output is not finite")
        del model
        torch.cuda.empty_cache()
    assert works, "Model output is not finite."
    # Greedy decoding without repetition penalty, since the label words appear in the prompt
    model.generation_config = GenerationConfig(
        do_sample=False, repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.convert_tokens_to_ids(t) for t in (END_TOKEN, "<|endoftext|>")])
    return model

# ----- Build the prompt (same for C3 and C4) -----
def build_prompt(tokenizer, comment):
    def chat(text):
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT.format(comment=text)}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(comment, add_special_tokens=False)["input_ids"]
    prompt, limit = chat(comment), MAX_LENGTH - 4   # reserve space for the label
    # Truncate the comment if the input is too long
    while (extra := len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) - limit) > 0:
        ids = ids[:-extra]
        prompt = chat(tokenizer.decode(ids))
    return prompt

# ----- Output parser: text to label id (-1 = invalid) -----
def parse_label(answer):
    """Return the label id if the answer contains exactly one label (English or Malay spelling)."""
    found = re.findall(r"\b(negati[vf]e?|neutral|positi[vf]e?)\b", answer.lower())
    labels = {"negative" if w.startswith("neg") else "positive" if w.startswith("pos") else "neutral" for w in found}
    return LABEL2ID[labels.pop()] if len(labels) == 1 else -1

# ----- Generate answers -----
@torch.inference_mode()
def generate_answers(model, tokenizer, prompts, batch_size=32):
    model.eval()
    tokenizer.padding_side = "left"
    answers = []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[start:start + batch_size], padding=True, add_special_tokens=False,
                          return_tensors="pt").to(model.device)
        output = model.generate(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                max_new_tokens=MAX_NEW_TOKENS)
        answers += tokenizer.batch_decode(output[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [a.strip() for a in answers]

class QwenPredictor:
    def __init__(self, output_dir, device=None):
        self.output_dir = Path(output_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = load_tokenizer()
        self.model = load_model(self.tokenizer, self.device)

    def predict(self, texts, configuration="C4", batch_size=32):
        texts = [texts] if isinstance(texts, str) else [str(t) for t in texts]
        config = configuration.upper()
        assert config in CONFIGS, f"configuration must be one of {CONFIGS}"
        if config == "C4" and not isinstance(self.model, PeftModel):
            self.model = PeftModel.from_pretrained(self.model, str(self.output_dir / "C4_LoRA")).eval()
        # C3 uses the base model without the adapter
        switch_off = config == "C3" and isinstance(self.model, PeftModel)
        prompts = [build_prompt(self.tokenizer, t) for t in texts]
        with self.model.disable_adapter() if switch_off else nullcontext():
            answers = generate_answers(self.model, self.tokenizer, prompts, batch_size)
        ids = [parse_label(a) for a in answers]
        return [{"text": t, "raw_text": a, "label_id": i, "sentiment": ID2LABEL.get(i, "invalid")}
                for t, a, i in zip(texts, answers, ids)]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--configuration", choices=CONFIGS, default="C4")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    print(QwenPredictor(args.output_dir).predict(args.text, args.configuration))
