"""Sentiment demo for Malaysian social media comments.

Main result from one model, plus an optional comparison of all five configurations:
C1, C2, C2B (XLM-RoBERTa) and C3, C4 (Malaysian-Qwen2.5-1.5B-Instruct).
The codes are used only in the code. The page shows the full model names.

Usage: python app.py --qwen_dir QWEN --xlmr_dir XLM_R --main C2 --share
"""
import argparse
import sys
import time
from html import escape
from pathlib import Path

import gradio as gr
import joblib
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negative", "neutral", "positive"]
XLMR_BASE = "FacebookAI/xlm-roberta-base"
BEST_MODEL = "C2"   # test score not significantly below C4, but much faster
XLMR_FOLDERS = {"C1": "C1_Frozen", "C2": "C2_Finetuned", "C2B": "C2B_ClassWeighted"}
MODEL_NAMES = {
    "C1": "XLM-RoBERTa, frozen + logistic regression",
    "C2": "XLM-RoBERTa, fine-tuned",
    "C2B": "XLM-RoBERTa, fine-tuned with class weights",
    "C3": "Malaysian-Qwen2.5-1.5B, zero-shot",
    "C4": "Malaysian-Qwen2.5-1.5B, fine-tuned with LoRA",
}
MAX_CHARS = 500
MAX_LENGTH = 128   # XLM-R input length, same as training


# ----- Theme: minimalist ratio (70% off-white, 20% soft beige, 10% pastel lilac and charcoal) -----
HEADING_FONT = "Newsreader"
BODY_FONT = "Inter"
MONO_FONT = "IBM Plex Mono"
LILAC = gr.themes.Color(c50="#F5F0FB", c100="#ECE3F7", c200="#DDCFF0", c300="#C3B1E1", c400="#B19DD6",
                        c500="#9C85C9", c600="#8169B3", c700="#68548F", c800="#4F406D", c900="#3A3050", c950="#2D2A32")


def make_theme():
    return gr.themes.Base(primary_hue=LILAC, secondary_hue=LILAC, neutral_hue=gr.themes.colors.stone,
                          radius_size=gr.themes.sizes.radius_lg,
                          font=[gr.themes.GoogleFont(BODY_FONT), "sans-serif"],
                          font_mono=[gr.themes.GoogleFont(MONO_FONT), "monospace"]).set(
        body_background_fill="#FAF8F5",
        body_text_color="#2D2A32",
        block_background_fill="#FFFFFF",
        block_border_color="#E8DFD5",
        block_shadow="none",
        block_label_text_color="#6B6470",
        input_background_fill="#FAF8F5",
        input_border_color="#E8DFD5",
        input_border_color_focus="#9C85C9",
        button_primary_background_fill="#C3B1E1",
        button_primary_background_fill_hover="#B19DD6",
        button_primary_border_color="#C3B1E1",
        button_primary_text_color="#2D2A32",
        checkbox_label_background_fill="#FAF8F5",
        checkbox_label_background_fill_selected="#FAF8F5",
        checkbox_label_border_width="0px",
    )


MESSAGES = {
    "negative": "This comment sounds negative. The writer seems upset, worried or critical.",
    "neutral": "This comment sounds neutral, more of a question or fact than a feeling.",
    "positive": "This comment sounds positive. The writer seems supportive, hopeful or grateful.",
    "invalid": "The model's answer did not match a label, so this one is unclear.",
}
LOW_CONFIDENCE = 0.60
STYLE = {   # emoji, fill, text, border
    "negative": ("😠", "#FEE2E2", "#991B1B", "#F3BDBD"),
    "neutral": ("😐", "#F5EFE6", "#57493A", "#DDD0BD"),
    "positive": ("😊", "#DCFCE7", "#166534", "#B2DDC1"),
    "invalid": ("❓", "#F5EFE6", "#57493A", "#DDD0BD"),
}
CSS = """
__FONTS__
footer {display: none !important}
.gradio-container {width: 100% !important; max-width: 1040px !important; margin: auto !important}
.gradio-container main, .gradio-container .wrap {width: 100% !important}
.topbar {display: flex; align-items: center; justify-content: space-between; padding: 14px 4px 18px;
         border-bottom: 1px solid #E8DFD5}
.brand {display: flex; align-items: center; gap: 14px}
.logo {width: 44px; height: 44px; border-radius: 12px; background: #C3B1E1; display: grid; place-items: center;
       font-size: 22px; box-shadow: 0 4px 14px #C3B1E155}
.brand-title {font-weight: 700; font-size: 19px; color: #2D2A32}
.brand-sub {font-size: 13px; color: #6B6470}
.status {background: #EFE8F8; color: #2D2A32; padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600}
.status b {color: #9C85C9}
.hero {text-align: center; padding: 34px 0 10px}
.hero h1 {font-size: 34px; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 10px; color: #2D2A32}
.hero p {font-size: 16px; color: #6B6470; margin: 0 auto; max-width: 660px; line-height: 1.55; text-wrap: balance}
.step {font-size: 12px; font-weight: 700; letter-spacing: .08em; color: #7A727E; text-transform: uppercase;
       margin: 22px 0 8px}
.input-card {background: #FFFFFF !important; border: 1px solid #E8DFD5 !important; border-radius: 20px !important;
             padding: 18px !important; box-shadow: 0 6px 24px rgba(45,42,50,.05); gap: 10px !important}
.input-card div, .input-card label {background: #FFFFFF !important; border: none !important}
.input-card textarea {border-radius: 12px !important}
.analyse-btn {box-shadow: 0 8px 22px #C3B1E155 !important; font-size: 16px !important;
              font-weight: 700 !important; min-height: 50px}
.result {border: 1.5px solid; border-radius: 20px; padding: 22px 24px}
.result .row {display: flex; justify-content: space-between; align-items: center}
.eyebrow {font-size: 12px; font-weight: 700; letter-spacing: .08em; color: #6B6470; text-transform: uppercase}
.pill {background: #FFFFFFCC; border: 1px solid #E8DFD5; padding: 4px 12px; border-radius: 999px; font-size: 13px;
       font-weight: 600; color: #2D2A32}
.sentiment {font-size: 34px; font-weight: 800; margin: 10px 0 2px; text-transform: capitalize}
.model {font-size: 14px; color: #6B6470; margin-bottom: 14px}
.bar-row {display: grid; grid-template-columns: 80px 1fr 48px; align-items: center; gap: 12px; margin: 7px 0;
          font-size: 14px; color: #2D2A32; text-transform: capitalize}
.bar {height: 10px; background: #FFFFFF; border-radius: 999px; overflow: hidden; border: 1px solid #E8DFD5}
.bar div {height: 100%; border-radius: 999px}
.raw {font-size: 14px; color: #2D2A32}
.raw code {background: #FFFFFF; border: 1px solid #E8DFD5; padding: 2px 8px; border-radius: 6px}
.empty {border: 1.5px dashed #E8DFD5; border-radius: 20px; padding: 34px; text-align: center; color: #7A727E;
        background: #FFFFFF}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px}
.mini {border: 1.5px solid; border-radius: 16px; padding: 14px 16px}
.mini .name {font-size: 13px; font-weight: 600; color: #2D2A32; margin: 0 0 8px; min-height: 51px; line-height: 1.3}
.mini .label {font-size: 19px; font-weight: 800; text-transform: capitalize}
.mini .meta {font-size: 12.5px; color: #6B6470; margin-top: 6px}
.note {font-size: 12.5px; color: #6B6470; margin-top: 22px; line-height: 1.5}
.quote {font-style: italic; font-size: 16px; color: #6B6470; margin: 12px 0 0}
.message {font-size: 16px; color: #2D2A32; margin: 2px 0 6px}
.unsure-tag {float: right; border: 1px solid #C9A45C; color: #7A5A1E; background: #FFFFFF; font-size: 11px; font-weight: 600;
             padding: 1px 8px; border-radius: 999px}
.unsure {font-size: 14px; color: #8A6A2F; margin: 0 0 6px}
.controls {align-items: center !important; gap: 14px !important}
.toggle {background: transparent !important; border: none !important; padding: 0 !important; min-width: 200px !important}
.toggle label {background: transparent !important; gap: 10px !important; font-weight: 600}
.toggle input[type=checkbox] {appearance: none; -webkit-appearance: none; width: 42px !important; height: 24px !important;
    border-radius: 999px !important; background: #CFC4B8 !important; background-image: none !important;
    position: relative; cursor: pointer; transition: background .2s; border: none !important; box-shadow: none !important}
.toggle input[type=checkbox]::after {content: ""; position: absolute; top: 3px; left: 3px; width: 18px; height: 18px;
    border-radius: 50%; background: #FFFFFF; transition: left .2s; box-shadow: 0 1px 3px rgba(0,0,0,.2)}
.toggle input[type=checkbox]:checked {background: #9C85C9 !important}
.toggle input[type=checkbox]:checked::after {left: 21px}
.step, .eyebrow {font-family: "__HEADING__", serif !important; text-transform: none; letter-spacing: 0; font-weight: 500; color: #2D2A32}
.step {font-size: 20px}
.eyebrow {font-size: 17px}
.hero h1, .brand-title {font-family: "__HEADING__", serif !important}
.hero h1 {font-size: 42px; font-weight: 500; letter-spacing: -0.015em; line-height: 1.15}
.brand-title {font-weight: 500; font-size: 22px}
.num, code {font-family: "IBM Plex Mono", monospace !important; white-space: nowrap}
@media (max-width: 640px) {
    .status {display: none}
    .logo {flex: 0 0 44px}
    .brand-title {font-size: 19px; line-height: 1.2}
    .hero h1 {font-size: 32px}
    .result .row {gap: 10px}
}
"""


def make_css():
    specs = {"Newsreader": "wght@400;500;600", "IBM Plex Mono": "wght@400;500;600"}
    fonts = "\n".join(f"@import url('https://fonts.googleapis.com/css2?family={f.replace(' ', '+')}:"
                      f"{specs.get(f, 'ital,wght@0,400;0,500;0,600;0,700;0,800;1,400')}&display=swap');"
                      for f in [HEADING_FONT, BODY_FONT, MONO_FONT])
    return CSS.replace("__FONTS__", fonts).replace("__HEADING__", HEADING_FONT)


LIGHT_MODE = """() => {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.href = url.href;
    }
}"""


# ----- XLM-RoBERTa (C1, C2, C2B) -----
class XLMRModel:
    def __init__(self, folder, config, device):
        self.config, self.device = config, device
        # Fine-tuning does not change the tokenizer, so the base one is used if the folder has none
        has_tokenizer = (Path(folder) / "tokenizer.json").is_file()
        self.tokenizer = AutoTokenizer.from_pretrained(folder if has_tokenizer else XLMR_BASE)
        if config == "C1":
            self.classifier = joblib.load(Path(folder) / "logistic_regression.joblib")
            self.model = AutoModel.from_pretrained(XLMR_BASE)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(folder)
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, text):
        batch = self.tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            output = self.model(**batch)
        if self.config == "C1":
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1)
            probs = self.classifier.predict_proba(pooled.float().cpu().numpy())[0]
            scores = {LABELS[int(c)]: float(p) for c, p in zip(self.classifier.classes_, probs)}
        else:
            probs = torch.softmax(output.logits.float(), dim=-1)[0].tolist()
            scores = dict(zip(LABELS, probs))
        return {"sentiment": max(scores, key=scores.get), "scores": scores, "raw_text": None}


# ----- Qwen (C3, C4) -----
class QwenModels:
    def __init__(self, qwen_dir, device):
        sys.path.append(str(qwen_dir))   # a predict_qwen.py in the working folder is used first
        from predict_qwen import QwenPredictor
        self.predictor = QwenPredictor(qwen_dir, device)
        self.predictor.predict("test", "C4")   # loads the adapter

    def predict(self, text, config):
        result = self.predictor.predict(text, config)[0]
        return {"sentiment": result["sentiment"], "scores": None, "raw_text": result["raw_text"]}


# ----- Load all available models -----
def load_models(qwen_dir, xlmr_dir, device):
    models = {}
    if xlmr_dir and Path(xlmr_dir).is_dir():
        for config, folder in XLMR_FOLDERS.items():
            path = Path(xlmr_dir) / folder
            needed = ["logistic_regression.joblib"] if config == "C1" else ["config.json", "model.safetensors"]
            absent = [name for name in needed if not (path / name).is_file()]
            if absent:
                print(f"Skipping {config}: {', '.join(absent)} not found in {path}")
                continue
            print(f"Loading {config}")
            models[config] = XLMRModel(path, config, device)
    if qwen_dir and Path(qwen_dir).is_dir():
        print("Loading C3 and C4")
        qwen = QwenModels(qwen_dir, device)
        models["C3"] = lambda text: qwen.predict(text, "C3")
        models["C4"] = lambda text: qwen.predict(text, "C4")
    assert models, "No models found. Check the model folders."
    missing = [c for c in ["C1", "C2", "C2B", "C3", "C4"] if c not in models]
    if missing:
        print("Not loaded:", ", ".join(missing))
    for config in models:   # warm-up, so the first displayed time is not inflated
        run_model(models, config, "test")
    return models


def pick_main(models, preferred):
    """Use the preferred model if it loaded, otherwise the best available one."""
    return next(c for c in [preferred, "C2", "C4", "C2B", "C1", "C3"] if c in models)


def run_model(models, config, text):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    model = models[config]
    result = model.predict(text) if isinstance(model, XLMRModel) else model(text)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {**result, "ms": (time.perf_counter() - start) * 1000}


# ----- Interface -----
EMPTY = '<div class="empty">Type a comment and click <b>Analyse sentiment</b> to see the result here.</div>'


def result_card(config, r, text):
    emoji, bg, fg, border = STYLE[r["sentiment"]]
    html = (f'<div class="result" style="background:{bg};border-color:{border}">'
            f'<div class="row"><span class="eyebrow">Main model</span>'
            f'<span class="pill num">⚡ {r["ms"]:.0f} ms</span></div>'
            f'<div class="quote">“{escape(text)}”</div>'
            f'<div class="sentiment" style="color:{fg}">{emoji} {r["sentiment"]}</div>'
            f'<div class="message">{MESSAGES[r["sentiment"]]}</div>')
    if r["scores"] and max(r["scores"].values()) < LOW_CONFIDENCE:
        html += '<div class="unsure">The model isn\'t very sure about this one.</div>'
    html += f'<div class="model">{MODEL_NAMES[config]}</div>'
    if r["scores"]:
        for label in sorted(r["scores"], key=r["scores"].get, reverse=True):
            p = r["scores"][label] * 100
            html += (f'<div class="bar-row"><span>{label}</span><div class="bar">'
                     f'<div style="width:{p:.1f}%;background:{STYLE[label][2]}"></div></div><span class="num">{p:.0f}%</span></div>')
    if r["raw_text"] is not None:
        html += f'<div class="raw">Model output: <code>{escape(r["raw_text"])}</code></div>'
    return html + "</div>"


def compare_cards(results):
    html = '<div class="grid">'
    for config, r in results.items():
        emoji, bg, fg, border = STYLE[r["sentiment"]]
        meta = (f'<span class="num">{max(r["scores"].values()) * 100:.0f}%</span> confidence' if r["scores"]
                else f'Output: <code>{escape(r["raw_text"])}</code>')
        low = r["scores"] and max(r["scores"].values()) < LOW_CONFIDENCE
        unsure = '<span class="unsure-tag">unsure</span>' if low else ""
        html += (f'<div class="mini" style="background:{bg};border-color:{border}">'
                 f'<div class="name">{MODEL_NAMES[config]}</div>'
                 f'<div class="label" style="color:{fg}">{emoji} {r["sentiment"]}</div>'
                 f'<div class="meta">{meta}</div><div class="meta">{unsure}<span class="num">{r["ms"]:.0f} ms</span></div></div>')
    return html + "</div>"


def create_demo(models, main, preferred=None):
    order = [c for c in ["C1", "C2", "C2B", "C3", "C4"] if c in models]

    def analyse(text, compare):
        text = (text or "").strip()
        if not text:
            raise gr.Error("Enter a comment.")
        if len(text) > MAX_CHARS:
            raise gr.Error(f"Enter a comment of up to {MAX_CHARS} characters.")
        result = run_model(models, main, text)
        if not compare:
            return result_card(main, result, text), gr.update(visible=False), gr.update(visible=False)
        results = {c: result if c == main else run_model(models, c, text) for c in order}
        return result_card(main, result, text), gr.update(visible=True), gr.update(value=compare_cards(results), visible=True)

    main_note = ""
    if preferred and preferred != main:
        main_note = f"Main model: {MODEL_NAMES[main]}, because {MODEL_NAMES[preferred]} is not loaded. "
    with gr.Blocks(title="Malaysian Social Media Comment Sentiment Analyser", theme=make_theme(), css=make_css(), js=LIGHT_MODE,
                   analytics_enabled=False) as demo:
        gr.HTML(
            '<div class="topbar"><div class="brand"><div class="logo">💬</div><div>'
            '<div class="brand-title">Malaysian Social Media Comment Sentiment Analyser</div>'
            '<div class="brand-sub">KD04403 NLP · Group 8 · XLM-RoBERTa and Qwen</div></div></div>'
            f'<div class="status"><b>●</b> {len(models)} models ready</div></div>'
            '<div class="hero"><h1>What\'s the feeling behind this comment?</h1>'
            '<p>Paste a social media comment to see if it\'s <b>negative</b>, <b>neutral</b> or <b>positive</b>. '
            'The model was trained on Malay, English and code-mixed comments from TikTok and X.</p></div>'
        )
        gr.HTML('<div class="step">Type a comment below</div>')
        with gr.Group(elem_classes="input-card"):
            text = gr.Textbox(show_label=False, lines=3, max_length=MAX_CHARS, container=False,
                              placeholder="Type a comment / Taip komen",
                              html_attributes=gr.InputHTMLAttributes(spellcheck=False))
        with gr.Row(elem_classes="controls"):
            compare = gr.Checkbox(label="Compare all models", container=False, scale=0, elem_classes="toggle")
            submit = gr.Button("✨ Analyse sentiment", variant="primary", elem_classes="analyse-btn", scale=1)
        gr.HTML('<div class="step">Result</div>')
        result = gr.HTML(EMPTY)
        compare_title = gr.HTML('<div class="step">All models</div>', visible=False)
        comparison = gr.HTML(visible=False)
        gr.HTML(
            f'<div class="note">{main_note}Confidence shows how sure the model is, not whether the answer is correct.</div>'
        )

        outputs = [result, compare_title, comparison]
        submit.click(analyse, [text, compare], outputs)
        text.submit(analyse, [text, compare], outputs)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen_dir", default="QWEN")
    parser.add_argument("--xlmr_dir", default="XLM_R")
    parser.add_argument("--main", default=BEST_MODEL, choices=list(MODEL_NAMES))
    parser.add_argument("--share", action="store_true", help="Create a public link")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(args.qwen_dir, args.xlmr_dir, device)
    main_model = pick_main(models, args.main)
    print("Main model:", MODEL_NAMES[main_model])
    create_demo(models, main_model, args.main).launch(share=args.share)


if __name__ == "__main__":
    main()
