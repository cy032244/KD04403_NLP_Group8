# Sentiment Analysis of Malaysian Social Media Comments Using a Transformer and a Large Language Model

KD04403 Natural Language Processing · Group Project · Semester 1 2026/2027
Faculty of Computing and Informatics, Universiti Malaysia Sabah

## Introduction to our project

When public security events happen in Malaysia (protests, floods, riots, illegal immigration issues),
people react quickly on TikTok and X. Knowing whether the public feels **positive, negative or neutral**
helps authorities and the media respond, but there are far too many comments to read by hand.

Two things make this hard to automate:
- **Code-mixing:** Malaysians often mix Malay and English in one comment, with slang and short forms.
- **Sarcasm:** a comment can look positive but mean the opposite.

Earlier work on the same dataset used Bi-LSTM and GRU models. We test two modern pretrained models
instead, each **before and after fine-tuning**:
- **XLM-RoBERTa**: a multilingual transformer encoder
- **Qwen2.5-1.5B-Instruct**: a large language model, fine-tuned with LoRA

## Research questions

1. How well do a multilingual transformer encoder and a large language model classify sentiment in
   code-mixed Malaysian comments, and at what computational cost?
2. To what extent does task-specific fine-tuning improve each model compared with using it without
   fine-tuning?
3. How does performance differ across Malay, English and code-mixed comments, and between sarcastic
   and non-sarcastic comments?

## Dataset

*Annotated Dataset for Bilingual Code-Mixed English-Malay Sentiment Analysis and Sarcasm Detection in
Public Security Domain* (Md Suhaimin, Ahmad Hijazi & Moung, 2024), Universiti Malaysia Sabah.

- 10,000 TikTok and X comments on public security events (protests, illegal immigration, riots,
  floods, haze), about 9,838 usable after cleaning
- Labels: positive / neutral / negative (3 expert annotators, majority vote), plus language
  (Malay, English, code-mixed) and sarcasm (sarcastic / not sarcastic)
- Source: https://doi.org/10.5281/zenodo.11642494 (CC BY 4.0)

The cleaned files in `data/` have usernames removed. They are split **70% train / 10% validation /
20% test**, keeping all comments from the same post together (seed 42).

## Experiment

| Config | Model | Setting |
|---|---|---|
| C1 | XLM-RoBERTa base | Frozen, plus a simple classifier (before fine-tuning) |
| C2 | XLM-RoBERTa base | Fully fine-tuned, with and without class weights (after fine-tuning) |
| C3 | Qwen2.5-1.5B-Instruct | Zero-shot prompting (before fine-tuning) |
| C4 | Qwen2.5-1.5B-Instruct | LoRA fine-tuning (after fine-tuning) |

Models were tuned on the validation set only. The test set was used **once**, by one team member,
to score all four configurations with the same evaluation notebook.

## Results

| Config | Accuracy | Macro-F1 | Training time | Speed (comments/s) |
|---|---|---|---|---|
| C1 | [ ] | [ ] | [ ] | [ ] |
| C2 | [ ] | [ ] | [ ] | [ ] |
| C3 | [ ] | [ ] | – | [ ] |
| C4 | [ ] | [ ] | [ ] | [ ] |

Full tables are in `results/`; figures are in `figures/`.

## Repository structure

| Folder | Contents | Owner |
|---|---|---|
| `notebooks/` | `01_data.ipynb`: clean, split and explore the data | M1 |
| | `02_train_xlmr.ipynb`: train C1 and C2 | M2 |
| | `03_train_qwen.ipynb`: run C3, train C4 | M3 |
| | `04_evaluate.ipynb`: test C1–C4 once; make tables | M4 |
| `data/` | `train.csv`, `val.csv`, `test.csv` (columns: id, text, label, lang_id, sarcasm, post_id; label: 0 negative, 1 neutral, 2 positive) | M1 |
| `results/` | `predictions_C1.csv` … `predictions_C4.csv`; `table_A_overall.csv`, `table_B_compute.csv`, `table_C_groups.csv`, `table_D_outputs.csv` | M4 |
| `figures/` | `eda_*.png` (M1), `arch_*.png` and `loss_*.png` (M2, M3), `pipeline.png` and `confusion_*.png` (M4), `demo_screenshot.png` (M3) | All |
| `app/` | `app.py`: demo app (page 1 predictions, page 2 results table) | M3 |

## How to run

Everything runs in **Google Colab** with a free **T4 GPU** (Runtime → Change runtime type → T4 GPU).
In the first cell of each notebook, get the repository and install the libraries:
`!git clone https://github.com/cy032244/KD04403_NLP_Group8`, then `%cd KD04403_NLP_Group8`,
then `!pip install -r requirements.txt`. Run the notebooks in order:

| Step | Notebook | GPU needed | Open |
|---|---|---|---|
| 1 | `notebooks/01_data.ipynb` | No | [Open in Colab](link) |
| 2 | `notebooks/02_train_xlmr.ipynb` | Yes | [Open in Colab](link) |
| 3 | `notebooks/03_train_qwen.ipynb` | Yes | [Open in Colab](link) |
| 4 | `notebooks/04_evaluate.ipynb` | Yes | [Open in Colab](link) |
| 5 | `app/app.py` (demo) | Yes | see the top of `app.py` |

Trained models are too large for GitHub, so they're stored on Google Drive.

## Team

| Member | Role |
|---|---|
|  | M1: Data engineer |
|  | M2: Encoder model developer (XLM-RoBERTa) |
|  | M3: LLM developer (Qwen + LoRA) and demo builder |
| Ong Chia Yin (BI23110241) | M4: Pipeline and evaluation engineer |

## References

- Dataset: https://doi.org/10.5281/zenodo.11642494, CC BY 4.0
- Md Suhaimin, M. S., Ahmad Hijazi, M. H., & Moung, E. G. (2024). Annotated dataset for sentiment
  analysis and sarcasm detection: Bilingual code-mixed English-Malay social media data in the public
  security domain. *Data in Brief*, 55, 110663. https://doi.org/10.1016/j.dib.2024.110663
- Baseline: Md Suhaimin, M. S., Wibowo, A., Moung, E. G., Anthony, P., & Ahmad Hijazi, M. H. (2026).
  Multitask deep learning for sentiment analysis with sarcasm detection in bilingual code-mixed
  social media content. *Bulletin of Electrical Engineering and Informatics*, 15(2), 1379–1390.
  https://doi.org/10.11591/eei.v15i2.10935
- XLM-RoBERTa base: https://huggingface.co/FacebookAI/xlm-roberta-base
- Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
