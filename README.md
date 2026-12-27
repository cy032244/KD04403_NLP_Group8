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
- **Malaysian-Qwen2.5-1.5B-Instruct**: a large language model by mesolitica, fine-tuned with LoRA

## Research questions

1. How well do a multilingual transformer encoder and a large language model classify sentiment in
   code-mixed Malaysian comments, and at what computational cost?
2. To what extent does task-specific fine-tuning improve each model compared with using it without
   fine-tuning?
3. How does performance differ across Malay, English and code-mixed comments, and between sarcastic
   and non-sarcastic comments?

## Dataset

*Annotated Dataset for Bilingual Code-Mixed English-Malay Sentiment Analysis and Sarcasm Detection in
Public Security Domain* (Md Suhaimin & Ahmad Hijazi, 2024), Universiti Malaysia Sabah.

- 10,000 TikTok and X comments on public security events (protests, illegal immigration, riots,
  floods, haze),  9,824 usable after cleaning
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
| C3 | Malaysian-Qwen2.5-1.5B-Instruct | Zero-shot prompting (before fine-tuning) |
| C4 | Malaysian-Qwen2.5-1.5B-Instruct | LoRA fine-tuning (after fine-tuning) |

Models were tuned on the validation set only. The test set was used **once**, by one team member,
to score all five configurations with the same evaluation notebook.

## Results

| Config | Accuracy (%) | Macro-F1 (%) | Training time per run (min) | Speed (comments/s) |
|---|---|---|---|---|
| C1 | 64.89 | 63.53 | 1.91 | 1,086.47 |
| C2 | 70.08 | 69.35 | 3.90 | 1,049.30 |
| C2B | 68.24 | 67.82 | 3.89 | 910.02 |
| C3 | 50.89 | 41.05 | – | 31.65 |
| C4 | 72.06 | 71.12 | 22.02 | 31.82 |

Full tables are in `results/`; figures are in `figures/`.

## Repository structure

| Folder / file | Contents | Owner |
|---|---|---|
| `notebooks/` | `01_data.ipynb`: clean, split and explore the data | M1 |
| | `02_train_xlmr.ipynb`: train C1, C2 and C2B | M2 |
| | `03_train_qwen.ipynb`: run C3, train C4 | M3 |
| | `04_evaluate.ipynb`: test all five configurations once; make the tables and figures | M4 |
| `data/` | `train.csv`, `val.csv`, `test.csv` (columns: text, label, lang_id, sarcasm, post_id; label: negative, neutral or positive); `cleaned_dataset.csv`; `cleaning_report.json`, `split_report.json` | M1 |
| `results/` | `table_A_overall.csv` (scores), `table_B_compute.csv` (cost), `table_C_groups.csv` (by language and sarcasm), `table_D_outputs.csv` (Qwen's raw answers), `table_E_significance.csv` (McNemar's test), `example_candidates.csv` (example comments for Table 6.4) | M4 |
| `figures/` | `confusion_all.png` (M4), `loss_qwen.png` (M3) | All |
| `app/` | `app.py`: Gradio demo that labels a typed comment, with a switch to compare all five models; `run_demo.ipynb`: runs the demo in Colab | M3 |
| main folder | `data.py` (M1); `train_xlmr.py`, `predict_xlmr.py` (M2); `train_qwen.py`, `predict_qwen.py` (M3) | All |

## Where the files are

| Location | What is there | Why |
|---|---|---|
| **GitHub** (this repo) | Code, notebooks, `data/train.csv`, `data/val.csv` and `data/test.csv`, result tables, figures | Small files that everyone can download |
| **Shared Google Drive** folder [`KD04403 NLP Group Project`](https://drive.google.com/drive/folders/1zH35wygu13Map6VAtm4AUAr-HhUqs-cf?usp=sharing) | `models/xlmr/`: the C1 classifier (about 21 MB) and the C2 and C2B models (about 1.1 GB each), with their training logs (M2)<br>`models/Qwen/`: the C4 LoRA adapter (about 17 MB) with its training logs (M3)<br>`For_M4/test.csv`: the test set, kept by M4 only until testing was finished. A copy is now in `data/`<br>`For_M4/results/`: the full prediction file of each configuration | The C2 and C2B models are too large for GitHub. The other files are kept here because the evaluation notebook reads them from Drive |

## How to run

Everything runs in **Google Colab** with a free **T4 GPU** (Runtime → Change runtime type → T4 GPU).

| Step | Notebook | GPU | Reads from | Saves to |
|---|---|---|---|---|
| 1 | `notebooks/01_data.ipynb` | No | Zenodo dataset | `data/` on GitHub |
| 2 | `notebooks/02_train_xlmr.ipynb` | Yes | GitHub (`data/`) | Drive (`MyDrive/XLM_R`), then copied to `models/xlmr/` |
| 3 | `notebooks/03_train_qwen.ipynb` | Yes | GitHub (`data/`) | Drive (`MyDrive/QWEN`), then copied to `models/Qwen/` |
| 4 | `notebooks/04_evaluate.ipynb` | Yes | GitHub (code, `data/`) and Drive (models, test set) | Drive (`For_M4/results/`); the tables were then copied to `results/` on GitHub |
| 5 | `app/run_demo.ipynb` (demo) | Yes | GitHub (`predict_qwen.py`) and Drive (models) | – |

**To try the demo only, run step 5.** The trained models are already in the shared Google Drive folder, so steps 1 to 4 are not needed.

**How to run each notebook:**

1. In Google Colab, choose **File → Open notebook → GitHub**, paste the link to this repository and select the notebook.
2. For steps 2 to 5, choose **Runtime → Change runtime type → T4 GPU**.
3. For steps 4 and 5, open the shared Google Drive folder above and add it to My Drive as a shortcut.
4. For step 4, change `RESULTS_DIR` in the settings cell to a folder in your own Google Drive, because the results are saved there.
5. Choose **Runtime → Run all** and allow access to Google Drive when asked. Each notebook installs the libraries it needs.

<details>
<summary><b>Optional: run the .py files without the notebooks</b> (click to open)</summary>

You need Python, and a GPU for everything except data.py. Run these commands first:

```
git clone https://github.com/cy032244/KD04403_NLP_Group8
cd KD04403_NLP_Group8
pip install -r requirements.txt
```

`requirements.txt` lists the libraries used in this project.

| File | What it does | Command |
|---|---|---|
| `data.py` | Cleans and splits the dataset. First download the CSV from Zenodo and put it in a folder named `01_Original_Dataset` | `python data.py` |
| `train_xlmr.py` | Trains C1, C2 and C2B, and saves them in `XLM_R` | `python train_xlmr.py` |
| `train_qwen.py` | Runs C3, trains C4, and saves the results in `QWEN` | `python train_qwen.py` |
| `predict_xlmr.py` | Labels one comment with C2 | `python predict_xlmr.py --output_dir XLM_R --text "banjir lagi"` |
| `predict_qwen.py` | Labels one comment with C4 | `python predict_qwen.py --output_dir QWEN --text "banjir lagi"` |
| `app/app.py` | Opens the demo | `PYTHONPATH=. python app/app.py --share` |

The two `predict` files and the demo need the trained models first. The evaluation is only in `04_evaluate.ipynb`.

</details>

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
- Previous Study: Md Suhaimin, M. S., Wibowo, A., Moung, E. G., Anthony, P., & Ahmad Hijazi, M. H. (2026).
  Multitask deep learning for sentiment analysis with sarcasm detection in bilingual code-mixed
  social media content. *Bulletin of Electrical Engineering and Informatics*, 15(2), 1379–1390.
  https://doi.org/10.11591/eei.v15i2.10935
- XLM-RoBERTa base: https://huggingface.co/FacebookAI/xlm-roberta-base
- Malaysian-Qwen2.5-1.5B-Instruct: https://huggingface.co/mesolitica/Malaysian-Qwen2.5-1.5B-Instruct
