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
- **Malaysian-Qwen2.5-1.5B-Instruct (mesolitica)**: a large language model, fine-tuned with LoRA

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
  floods, haze), about 9,824 usable after cleaning
- Labels: positive / neutral / negative (3 expert annotators, majority vote), plus language
  (Malay, English, code-mixed) and sarcasm (sarcastic / not sarcastic)
- Source: https://doi.org/10.5281/zenodo.11642494 (CC BY 4.0)

The cleaned files in `data/` have usernames removed. They are split **70% train / 10% validation /
20% test**, keeping all comments from the same post together (seed 42).

## Experiment

| Config | Model | Setting |
|---|---|---|
| C1 | XLM-RoBERTa base | Frozen, plus a simple classifier (before fine-tuning) |
| C2 | XLM-RoBERTa base | Fully fine-tuned, without class weights (after fine-tuning) |
| C2B | XLM-RoBERTa base | Fully fine-tuned, with class weights (after fine-tuning) |
| C3 | Qwen2.5-1.5B-Instruct | Zero-shot prompting (before fine-tuning) |
| C4 | Qwen2.5-1.5B-Instruct | LoRA fine-tuning (after fine-tuning) |

Models were tuned on the validation set only. The test set was used **once**, by one team member,
to score all five configurations with the same evaluation notebook.

## Results

| Config | Accuracy (%) | Macro-F1 (%) | Training time per run (min) | Speed (comments/s) |
|---|---|---|---|---|
| C1 | 64.89 | 63.53 | 1.91 | 1,086 |
| C2 | 70.08 | 69.35 | 3.90 | 1,049 |
| C2B | 68.24 | 67.82 | 3.89 | 910 |
| C3 | 50.89 | 41.05 | – | 32 |
| C4 | 72.06 | 71.12 | 22.02 | 32 |
Full tables are in `results/`; figures are in `figures/`.

## Repository structure

| Folder / file | Contents | Owner |
|---|---|---|
| `notebooks/` | `01_data.ipynb`: clean, split and explore the data | M1 |
| | `02_train_xlmr.ipynb`: train C1, C2 and C2B | M2 |
| | `03_train_qwen.ipynb`: run C3, train C4 | M3 |
| | `04_evaluate.ipynb`: test all five configurations once; make the tables and figures | M4 |
| `data/` | `train.csv`, `val.csv` (columns: text, label, lang_id, sarcasm, post_id; label: negative, neutral or positive); `cleaned_dataset.csv`; `cleaning_report.json`, `split_report.json`, `test.csv` | M1 |
| `results/` | `table_A_overall.csv` (scores), `table_B_compute.csv` (cost), `table_C_groups.csv` (by language and sarcasm), `table_D_outputs.csv` (Qwen's raw answers), `table_E_significance.csv` (McNemar's test), `example_candidates.csv` (example comments for Table 6.4) | M4 |
| `figures/` | `confusion_all.png` (M4), `loss_qwen.png` (M3) | All |
| `app/` | `app.py`: Gradio demo that labels a typed comment, with a switch to compare all five models | M3 |
| main folder | `data.py`, `m1_pipeline.py` (M1); `train_xlmr.py`, `predict_xlmr.py` (M2); `train_qwen.py`, `predict_qwen.py` (M3) | All |

## How to run

Everything runs in **Google Colab** with a free **T4 GPU** (Runtime → Change runtime type → T4 GPU).
In the first cell of each notebook, get the repository and install the libraries:
`!git clone https://github.com/cy032244/KD04403_NLP_Group8`, then `%cd KD04403_NLP_Group8`,
then `!pip install -r requirements.txt`. Run the notebooks in order:

| Step | Notebook | GPU needed |
|---|---|---|
| 1 | `notebooks/01_data.ipynb` | No |
| 2 | `notebooks/02_train_xlmr.ipynb` | Yes |
| 3 | `notebooks/03_train_qwen.ipynb` | Yes |
| 4 | `notebooks/04_evaluate.ipynb` | Yes |
| 5 | `app/app.py` (demo) | Yes | see the top of `app.py` |

Trained models are too large for GitHub, so they're stored on Google Drive.

## Team

| Member | Role |
|---|---|
| Harvey Maxwell (BI21110345) | M1: Data engineer |
| Tam Yi Qing (BI23110092) | M2: Encoder model developer (XLM-RoBERTa) |
| Voo Xin Rou (BI23110233) | M3: LLM developer (Qwen + LoRA) and demo builder |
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
