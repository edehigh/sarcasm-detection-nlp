# Sarcasm Detection Using Sentiment Incongruity and Linguistic Features

An NLP project investigating sarcasm detection in English tweets using TF-IDF, VADER sentiment analysis, localized sentiment incongruity, linguistic features, and traditional machine-learning classifiers.

## 1. Project Overview

This project investigates whether localized sentiment incongruity and linguistic features can improve binary sarcasm detection.

The system classifies each tweet as:

- `0`: Non-sarcastic
- `1`: Sarcastic

We compare conventional machine-learning baselines against sentiment-enhanced models. We also examine two follow-up questions: whether sliding-window sentiment segmentation works better than non-overlapping segmentation, and how much class weighting changes the results.

## 2. Quick Start

```bash
git clone https://github.com/edehigh/sarcasm-detection-nlp.git
cd sarcasm-detection-nlp
python -m pip install -r requirements.txt      # skip if the packages are already installed
python -m nltk.downloader vader_lexicon        # skip if the lexicon is already installed
cd notebooks
jupyter notebook                               # then run notebooks 00 to 05 in order
```

All six notebooks together run in under one minute on a laptop CPU. No GPU is needed.

To run everything from the command line instead:

```bash
cd notebooks
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

## 3. Dataset

The dataset is obtained from the iSarcasmEval shared task introduced by Abu Farha et al. (2022). We use the English dataset from Subtask A.

The repository contains:

| File | Description | Rows | Usable records |
|---|---|---:|---:|
| `data/raw/train.En.csv` | Original training dataset, unmodified | 3,468 | 3,467 |
| `data/raw/task_A_En_test.csv` | Official English test dataset | 1,400 | 1,400 |

One training row has no tweet text. The data loader (`src/data_loader.py`) skips it, which leaves 3,467 usable training tweets. The file itself is not edited.

The usable training tweets are split into:

- Training: 2,773 tweets (80%)
- Validation: 694 tweets (20%)

We use stratified splitting with `random_state=42`.

For final evaluation, models are retrained on all 3,467 usable training tweets and evaluated on the official test dataset.

The official test data is not used for model training, model selection, or hyperparameter selection.

## 4. Project Structure

```text
sarcasm-detection-nlp/
├── data/
│   ├── annotations/
│   │   └── false_negative_reading.csv
│   └── raw/
│       ├── train.En.csv
│       └── task_A_En_test.csv
├── notebooks/
│   ├── 00_environment_check.ipynb
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_validation_experiments.ipynb
│   ├── 03_test_evaluation.ipynb
│   ├── 04_sliding_window_experiment.ipynb
│   ├── 05_class_weight_experiment.ipynb
│   ├── 06_frozen_encoder_experiment.ipynb
│   ├── 07_proposal_checks.ipynb
│   ├── 08_additional_experiments.ipynb
│   └── 09_finetune_bertweet.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── sentiment_features.py
│   ├── linguistic_features.py
│   ├── style_features.py
│   ├── features.py
│   ├── models.py
│   ├── experiment_models.py
│   ├── encoder_features.py
│   ├── class_ratio.py
│   ├── evaluation.py
│   └── tables.py
├── reports/
│   ├── figures/
│   │   ├── class_weighting/
│   │   ├── sliding_window/
│   │   └── test_evaluation/
│   ├── validation/
│   │   └── validation_metrics.csv
│   ├── test_evaluation/
│   │   ├── test_metrics.csv
│   │   ├── validation_test_comparison.csv
│   │   ├── experimental_findings.txt
│   │   └── error_analysis/
│   ├── sliding_window/
│   │   ├── sliding_window_metrics.csv
│   │   └── segmentation_comparison.csv
│   ├── class_weighting/
│   │   ├── class_weight_metrics.csv
│   │   └── cross_validation_summary.csv
│   ├── frozen_encoders/      (notebook 06)
│   ├── proposal_checks/      (notebook 07)
│   └── extended/             (notebooks 08 and 09)
├── .gitignore
├── LICENSE-DATA
├── README.md
└── requirements.txt
```

The `src/` directory contains the reusable implementation. The notebooks call those modules and add the explanation, results, and figures.

| Module | Responsibility |
|---|---|
| `src/data_loader.py` | Load a CSV file, validate its columns and labels, skip empty tweets |
| `src/sentiment_features.py` | Create the VADER analyzer; whole-text, non-overlapping, and sliding-window sentiment features |
| `src/linguistic_features.py` | Tokenize a tweet; count exclamation marks, question marks, negations, and intensifiers |
| `src/features.py` | Apply a feature extractor to every text; append feature arrays to the TF-IDF matrix |
| `src/style_features.py` | Normalize a tweet (remove URLs, mentions and '#'); count 14 surface style cues |
| `src/models.py` | Create Logistic Regression and Linear SVM with one shared configuration |
| `src/experiment_models.py` | Lexical models, encoder heads, cross-validation splits and averaging shared by notebooks 06 and 08 |
| `src/encoder_features.py` | Embed tweets with a frozen pretrained encoder and cache the vectors |
| `src/class_ratio.py` | True and false positive rates, F1 at another class share, paired bootstrap |
| `src/evaluation.py` | Compute, print, save, and load metrics; plot confusion matrices |
| `src/tables.py` | Print and save small result tables without Pandas |

## 5. Requirements

| Package | Version used for the saved results | Purpose |
|---|---|---|
| NumPy | 2.5.1 | Numerical feature arrays |
| SciPy | 1.18.0 | Sparse feature matrices |
| scikit-learn | 1.9.0 | Machine-learning models and evaluation |
| NLTK | 3.10.2 | VADER sentiment analysis |
| Matplotlib | 3.11.1 | Data visualization |
| ipykernel | 7.3.0 | Jupyter notebook execution |

The saved results were produced with Python 3.12 and the versions above, which are pinned in `requirements.txt`.

No notebook needs Pandas. Small result tables are printed and saved by `src/tables.py`. Only the development scripts in `research/experiments/` import Pandas; their results are reproduced by notebooks 06 to 09.

The code does not depend on these exact versions. It was also run end to end with Python 3.9, scikit-learn 1.2.2, NumPy 1.26.4, SciPy 1.10.1, Matplotlib 3.5.3, Pandas 1.5.3, and NLTK 3.8.1. See Section 12 for how the results compared.

## 6. Installation and Environment Setup

### Option A: Use an existing environment (for example the course virtual environment)

1. Activate the environment.
2. Open `notebooks/00_environment_check.ipynb` and run it.

Notebook 00 lists every required package, reports any that are missing, and checks that the VADER lexicon is available. If it ends with `Environment is ready.`, no installation is needed.

If a package is missing, install it with `python -m pip install <package>`. Unpinned versions are fine.

### Option B: Create a new virtual environment

```bash
python -m venv .venv
```

Activate it. On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### The VADER lexicon

VADER requires one additional NLTK data resource. Install it with:

```bash
python -m nltk.downloader vader_lexicon
```

If the lexicon is missing when a notebook starts, the project tries to download it automatically (`get_vader_analyzer()` in `src/sentiment_features.py`). That needs an internet connection once. If the download fails, the notebook stops with a message that shows the command above.

### Jupyter kernel (optional)

If you created a new environment, register it as a Jupyter kernel:

```bash
python -m ipykernel install --user --name sarcasm-nlp --display-name "Python (Sarcasm NLP)"
```

Open the notebooks in PyCharm, VS Code, or Jupyter and select the registered kernel.

## 7. Implementation

### 7.1 Data Loading

The `src/data_loader.py` module loads CSV files, extracts tweet text and binary labels, and excludes empty tweets.

Python's built-in `csv` module is used instead of Pandas.

### 7.2 TF-IDF Features

Tweets are converted into numerical representations using scikit-learn's `TfidfVectorizer`.

The vocabulary is learned exclusively from the training data.

The final training vocabulary contains 10,469 unique terms.

### 7.3 VADER Sentiment Features

We use VADER to obtain compound sentiment scores.

The whole-text sentiment baseline uses four VADER scores:

- Negative
- Neutral
- Positive
- Compound

### 7.4 Localized Sentiment Features

We calculate two features from local text segments:

**Sentiment range**

The difference between the maximum and minimum segment-level compound scores:

$$
R = \max\nolimits_i(s_i) - \min\nolimits_i(s_i)
$$

**Polarity contrast**

A binary feature indicating whether both positive and negative segment-level sentiment occur:

$$
C =
\begin{cases}
1, & \max_i(s_i) \geq 0.05 \text{ and } \min_i(s_i) \leq -0.05 \\
0, & \text{otherwise}
\end{cases}
$$

Here, \(s_i\) represents the VADER compound score for segment \(i\).

These features adapt established sentiment-incongruity and polarity-based feature-engineering ideas.

### 7.5 Segmentation Strategies

Two approaches are investigated:

**Non-overlapping segmentation**

- Chunk size: 4 tokens
- Consecutive chunks do not overlap
- The final chunk may contain fewer than 4 tokens

**Sliding-window segmentation**

- Window size: 4 tokens
- Stride: 1 token
- Consecutive windows overlap
- Tweets shorter than 4 tokens are treated as a single window

Both strategies produce the same two localized sentiment features.

### 7.6 Linguistic Features

Four count-based linguistic features are extracted:

1. Number of exclamation marks
2. Number of question marks
3. Number of predefined negation words
4. Number of predefined intensifiers

Before counting, typographic apostrophes are converted to straight ones, so that `don’t` and `don't` are both counted as negations. Many tweets in this dataset use the typographic form.

These features are combined with TF-IDF and localized sentiment features.

### 7.7 Classifier Settings

All classifiers are created in `src/models.py`, so every notebook uses the same configuration.

| Classifier | Settings |
|---|---|
| Logistic Regression | `max_iter=10000`, `tol=1e-8`, `random_state=42` |
| Linear SVM | `max_iter=10000`, `random_state=42` |
| Multinomial Naive Bayes | scikit-learn defaults |

Class weights are the scikit-learn default (all examples weighted equally) in notebooks 02 to 04. Notebook 05 compares the default with `class_weight="balanced"`.

The strict tolerance for Logistic Regression is deliberate. With scikit-learn's default tolerance, the optimizer stops early, and a few tweets near the decision boundary were classified differently by different scikit-learn versions. The strict setting removes almost all of that variation (Section 12).

## 8. Evaluated Models

Nine model configurations are evaluated in notebooks 02 to 04:

| # | Model |
|---|---|
| 1 | Majority Class Baseline |
| 2 | TF-IDF + Logistic Regression |
| 3 | TF-IDF + Multinomial Naive Bayes |
| 4 | TF-IDF + Linear SVM |
| 5 | TF-IDF + Whole-Text VADER + Logistic Regression |
| 6 | TF-IDF + Localized VADER + Linguistic Features + Logistic Regression (Proposed Model) |
| 7 | TF-IDF + Localized VADER + Logistic Regression (Ablation 1) |
| 8 | TF-IDF + Linguistic Features + Logistic Regression (Ablation 2) |
| 9 | TF-IDF + Sliding-Window VADER + Linguistic Features + Logistic Regression |

The proposed model uses non-overlapping segmentation. Model 9 replaces this with sliding-window segmentation.

Notebook 05 adds a grid of 16 configurations: Logistic Regression or Linear SVM, default or balanced class weights, and four feature sets (TF-IDF, + localized VADER, + linguistic, proposed).

## 9. Running the Experiments

Run the notebooks in numerical order, from the `notebooks/` directory:

| Notebook | Purpose | Writes |
|---|---|---|
| `00_environment_check.ipynb` | Verify packages, the VADER lexicon, and the `src` imports | nothing |
| `01_dataset_exploration.ipynb` | Explore the dataset, class balance, and the localized sentiment features | 2 figures |
| `02_validation_experiments.ipynb` | Train models 1 to 8 and evaluate them on the validation split | `reports/validation/`, 7 figures |
| `03_test_evaluation.ipynb` | Retrain models 1 to 8 on all training data, evaluate on the official test set, run the error analysis | `reports/test_evaluation/`, 2 figures |
| `04_sliding_window_experiment.ipynb` | Compare non-overlapping and sliding-window segmentation | `reports/sliding_window/`, 1 figure |
| `05_class_weight_experiment.ipynb` | Measure the effect of class weighting, with cross-validation and a comparison with published results | `reports/class_weighting/`, 1 figure |
| `06_frozen_encoder_experiment.ipynb` | Optional. Test frozen Twitter encoders, threshold tuning and the effect of the class share. Needs `torch` and `transformers` | `reports/frozen_encoders/`, 1 figure |
| `07_proposal_checks.ipynb` | Compare localized with whole-text sentiment under class weighting, bootstrap the test differences, and analyze the errors | `reports/proposal_checks/` |
| `08_additional_experiments.ipynb` | Why the follow-up model raises more false alarms on the test set, a learning curve, and a second data set (SemEval-2018 irony). Needs `torch` and `transformers`; run after notebook 06 | `reports/extended/` |
| `09_finetune_bertweet.ipynb` | Fine-tuned BERTweet benchmark, three seeds. Needs a GPU | `reports/extended/finetune_reference.csv` |

Order matters in two places: notebook 03 reads `reports/validation/validation_metrics.csv`, which notebook 02 writes, and notebook 08 reuses the embeddings that notebook 06 caches in `data/cache/`. Notebook 08 downloads the two SemEval-2018 files (about 0.5 MB) into `data/external/` on its first run.

Cached embeddings. The frozen-encoder embeddings of all tweets are stored in `data/cache/` (84 MB). Notebooks 06 and 08 load them instead of recomputing them, so every machine gets exactly the same numbers and no model needs to be downloaded. To recompute the embeddings from the tweets, delete `data/cache/` before running notebook 06; the first run then downloads four models (about 3 GB), and the last digits of a few encoder results can change slightly with the PyTorch version.

Working directory: the notebooks expect to be executed from the `notebooks/` directory, because project paths are resolved relative to the notebook working directory. If a notebook reports that it cannot import `src`, confirm that its working directory is `notebooks/`.

Every number in the `reports/` files is computed by the notebooks. No result is typed in by hand.

## 10. Evaluation Metrics

We report:

- Accuracy
- Precision for the sarcastic class
- Recall for the sarcastic class
- F1 score for the sarcastic class
- Macro-averaged F1

Confusion matrices are also used to analyze classification errors.

Sarcastic-class F1 is the primary metric. It is the official metric of iSarcasmEval Subtask A, and accuracy is misleading here because the dataset is imbalanced: a model that never predicts sarcasm reaches 85.71% accuracy on the test set.

## 11. Results

### 11.1 Official test results with default class weights (notebooks 03 and 04)

| Model | Sarcastic F1 | Macro-F1 |
|---|---:|---:|
| Majority Class | 0.0000 | 0.4615 |
| TF-IDF + Logistic Regression | 0.0660 | 0.4948 |
| TF-IDF + Multinomial NB | 0.0000 | 0.4615 |
| TF-IDF + Linear SVM | **0.2310** | **0.5549** |
| TF-IDF + Whole-Text VADER + LR | 0.0660 | 0.4948 |
| Proposed Model | 0.0818 | 0.5018 |
| Ablation 1 (Localized VADER) | 0.0657 | 0.4944 |
| Ablation 2 (Linguistic) | 0.0826 | 0.5026 |
| Sliding-Window Proposed Model | 0.0818 | 0.5018 |

- The Linear SVM baseline achieves the highest sarcastic-class F1 score.
- The proposed model improves slightly over the TF-IDF + Logistic Regression baseline, but it finds only 9 of the 200 sarcastic test tweets.
- The linguistic-only ablation scores slightly higher than the full proposed model, so these results do not show an additional benefit from localized VADER features.
- Sliding-window segmentation gives the same test scores as non-overlapping segmentation.
- For reference, labelling every test tweet as sarcastic gives a sarcastic F1 of 0.2500 (precision 0.1429, recall 1.0000). Notebook 03 saves this to `reports/test_evaluation/trivial_reference.csv`.

### 11.2 Effect of class weighting (notebook 05)

With default class weights, Logistic Regression almost never predicts "sarcastic". Class weighting changes that:

| Model (official test set) | Sarcastic F1 | Recall |
|---|---:|---:|
| TF-IDF + LR, default weights | 0.0660 | 0.0350 |
| TF-IDF + LR, balanced weights | 0.2904 | 0.4850 |
| TF-IDF + Linguistic + LR, balanced weights (selected on validation) | 0.2912 | 0.4900 |
| Proposed features + LR, balanced weights | 0.3231 | 0.5250 |

- Class weighting has a much larger effect than any of the added features.
- The model selected on the validation split reaches a test F1 of 0.2912.
- The proposed feature set has the highest test score (0.3231), but validation did not select it. The report presents it as the main result because it was fixed in the proposal before any results were seen, and it also reports the validation-selected model.
- In repeated cross-validation on the training data, linguistic features give a small, consistent gain (+0.0144 on average, better in 14 of 15 splits). Localized VADER features give none (-0.0016 on average). On the test set, localized VADER features appear to help by about 0.03. Notebook 07 explains this difference (section 11.6).

### 11.3 Comparison with published results

The iSarcasmEval organizers report results on the same test set with the same metric (Abu Farha et al., 2022, Table 6).

| System | Sarcastic F1 |
|---|---:|
| Top-ranked team (rank 1 of 43) | 0.605 |
| Organizers' BERT baseline | 0.348 |
| Our validation-selected model (balanced weights) | 0.2912 |
| Organizers' SVM baseline | 0.275 |
| Our TF-IDF + Linear SVM (default weights) | 0.2310 |
| Our proposed model (default weights) | 0.0818 |

### 11.4 Frozen Twitter encoders (notebook 06, optional)

Notebook 06 tests a second proposed method. Two language models pretrained on tweets (BERTweet and Twitter RoBERTa) read each tweet and turn it into one vector. The models are frozen, which means their weights are never updated. A class-weighted Logistic Regression is trained on each set of vectors, and the two probabilities are averaged. Nothing is fine-tuned, so no GPU is needed. The whole notebook runs in about 2 minutes on a laptop CPU once the models are downloaded.

Every choice was fixed from cross-validation on the training set before the test set was evaluated. The plan is in `research/protocol.md`.

| Model | CV ROC AUC | Test ROC AUC | Test sarcastic F1 |
|---|---:|---:|---:|
| Word TF-IDF, class-weighted LR (raw text) | 0.6202 | 0.6214 | 0.2904 |
| Word + character TF-IDF + style counts | 0.6388 | 0.6322 | 0.3034 |
| General sentence encoder (MiniLM) | 0.6265 | 0.6223 | 0.3096 |
| BERTweet alone | 0.7481 | 0.6871 | 0.3312 |
| **Proposed: BERTweet + Twitter RoBERTa** | **0.7661** | **0.7195** | **0.3732** |
| With a third encoder trained on irony labels | 0.7718 | 0.7425 | 0.3844 |

ROC AUC measures how well a model ranks sarcastic tweets above non-sarcastic ones. It does not depend on the decision threshold or on the share of sarcastic tweets.

Findings:

- The proposed method reaches a test F1 of 0.3732 (95% bootstrap interval 0.3284 to 0.4162). The gain over the best lexical model is +0.0696 (interval +0.0219 to +0.1177).
- Pretraining on tweets is what helps. The three Twitter encoders score 0.7378 to 0.7481 in cross-validation whether they were also trained on sentiment labels, irony labels or no labels. A general sentence encoder scores 0.6265, no better than TF-IDF features.
- Tuning the decision threshold raises F1 in cross-validation (by up to +0.0625) but not on the test set (mean change -0.0131, no model gains more than +0.01).
- The share of sarcastic tweets explains most of the gap between validation and test scores. The training data is 25.0% sarcastic and the test data 14.3%. For the lexical model, cross-validation F1 is 0.3820. The same true positive and false positive rates give 0.2886 at the test share. The measured test F1 is 0.3034.
- The encoder models lose some ranking quality on the test set (ROC AUC 0.7661 to 0.7195), so their test F1 is below the converted value (0.4071 converted, 0.3732 measured).

Notebook 06 needs two extra packages and an internet connection for the first run:

```bash
python -m pip install -r requirements-encoders.txt
```

The course virtual environment already contains `torch` and `transformers`, so no installation is needed there. The first run downloads four models, about 3 GB in total. Notebooks 00 to 05 and 07 do not need these packages.

### 11.5 Additional experiments (notebooks 08 and 09)

These analyses were planned in `research/protocol.md` (addendum 4) before they were run. They were first run as development scripts in `research/experiments/`; notebooks 08 and 09 now reproduce every number that the report uses, without Pandas.

| Analysis | Notebook | Main result |
|---|---|---|
| Why the follow-up model raises more false alarms on the test set (post-hoc) | 08 | False positive rate 0.2563 in cross-validation and 0.3383 on the test set. Tweet length alone gives ROC AUC 0.4919 on the training set and 0.6908 on the test set |
| Learning curve | 08 | The proposed method with 277 training tweets (ROC AUC 0.6837) beats the lexical model with all 2,773 (0.6388) |
| Second data set (SemEval-2018 irony detection), no re-tuning | 08 | Proposed method test F1 0.7217; word TF-IDF 0.5941; labelling every tweet as ironic 0.5680. Adding VADER features to TF-IDF changes cross-validation AUC by -0.0002 |
| Fine-tuned BERTweet benchmark, 3 seeds | 09 | Seeds 42 and 44 reach 0.42 to 0.45 test F1 in every run (mean 0.436 in the saved run). Seed 43 reached 0.449 in the first run but failed to learn in the three later runs (F1 0.195, 0.000 and 0.000). GPU fine-tuning is not deterministic, so scores change between runs; the saved notebook shows the latest run |

Notebook 08 reuses the embeddings that notebook 06 caches and downloads the two SemEval-2018 files from the public repository `Cyvhee/SemEval2018-Task3` on its first run. Notebook 09 needs a GPU; without one it stops with a message.

### 11.6 Checks promised in the proposal (notebook 07)

The proposal asks whether localized sentiment adds information, and whether it has an advantage over whole-text sentiment. All models below are class-weighted Logistic Regression on the official test set.

| Feature set | Sarcastic F1 | Gain over TF-IDF | 95% bootstrap interval |
|---|---:|---:|---|
| TF-IDF | 0.2904 | | |
| + Whole-text VADER (proposal baseline 5) | 0.3199 | +0.0295 | +0.0080 to +0.0525 |
| + Localized VADER | 0.3156 | +0.0252 | +0.0064 to +0.0460 |
| + Linguistic | 0.2912 | +0.0008 | -0.0153 to +0.0173 |
| Proposed | 0.3231 | +0.0327 | +0.0086 to +0.0572 |

The interval comes from a paired bootstrap, which redraws the 1,400 test tweets 10,000 times and recomputes the F1 difference each time.

- The proposed model beats TF-IDF alone on the test set. The interval for the gain excludes zero.
- Localized sentiment shows no advantage over whole-text sentiment. The test difference is -0.0043 (interval -0.0252 to +0.0160). In cross-validation, localized VADER is better in 5 of 15 splits.
- The test gain from sentiment features reflects a difference between the training and test data. Used alone, the sentiment range has a ROC AUC of 0.5249 on the training data and 0.7061 on the test data. A value of 0.5 means no better than chance.
- Most sarcastic tweets do not contain a visible contradiction. Only 23.53% of sarcastic training tweets and 29.00% of sarcastic test tweets have both a positive and a negative 4-token chunk. The largest group has positive chunks only (39.56% and 56.00%).
- Most missed sarcasm needs knowledge that is not in the tweet. Of 40 randomly drawn false negatives, 6 show the contradiction in their words, 11 need general world knowledge, 15 need a specific outside reference, and 8 are other cases. All three authors checked the labels; no agreement score was computed.

## 12. Reproducibility Notes

- Training/validation split uses `random_state=42`. Classifiers use `random_state=42`.
- The original training and official test datasets are kept separate.
- TF-IDF is fitted only on training data.
- Model configurations are defined once in `src/models.py` and reused by every notebook.
- The same evaluation metrics, computed by `src/evaluation.py`, are used across models.
- Results are saved as CSV files and figures by the notebooks, with metrics rounded to four decimals.
- The notebooks in this repository are saved with their outputs, executed top to bottom from a clean kernel.

Tested environments. The notebooks were executed from a clean kernel in three environments:

| Environment | Outcome |
|---|---|
| Python 3.12, versions pinned in `requirements.txt` | All notebooks run without errors. These are the saved results. |
| Course virtual environment on the NLP VM (Python 3.12.3, scikit-learn 1.9.0, torch 2.13.0, transformers 5.14.1, no Pandas, 4 CPU cores, 5.8 GiB of memory, no GPU) | Notebooks 00 to 08 run without errors from a fresh copy in 2,274 seconds in total (37.9 minutes): 00 to 05 and 07 take 174 s, 06 takes 461 s and 08 takes 1,639 s, with at most 1.2 GB of memory. The committed embeddings are loaded, so no model is downloaded. Notebook 09 stops with a message because there is no GPU. Notebook 06 takes 793 of those seconds, including the model downloads, and uses at most 2.3 GB of memory. See the note below for how the results compared. |
| Python 3.9, scikit-learn 1.2.2, NumPy 1.26.4, SciPy 1.10.1, Matplotlib 3.5.3, Pandas 1.5.3, NLTK 3.8.1 | All six notebooks run without errors. Every result file is identical to the saved one, with one exception below. |

Results in the course virtual environment. 29 of the 35 result files are identical to the saved ones. The other six differ only in the fourth decimal of a few values (at most 0.0021), because Linux and macOS round floating-point operations slightly differently; every number quoted in the report is unchanged, including the test F1 of the proposed method (0.3732) and the mean threshold-tuning change on the test set (-0.013).

Known version-dependent result. In notebook 05, one tweet lies almost exactly on the decision boundary of one configuration (class-weighted Logistic Regression with TF-IDF and linguistic features, official test set). The older environment classifies it differently, which changes that configuration's test F1 from 0.2912 to 0.2938. All validation results, all results of notebooks 02 to 04, and the other 31 rows of notebook 05's metrics file are identical in both environments.

Notebook 07 in the older environment. The same boundary tweet changes the "+ Linguistic" test row in the same way (0.2912 to 0.2938). Three cross-validation gains differ by at most 0.0004. No interval changes side with respect to zero, and all error-analysis files are identical.

## 13. Saved Results

Experimental outputs are organized under `reports/`.

- `reports/validation/`: Validation metrics.
- `reports/test_evaluation/`: Official test metrics, comparisons, findings, and error analysis.
- `reports/sliding_window/`: Sliding-window metrics and segmentation comparisons.
- `reports/class_weighting/`: Class-weighting metrics and the cross-validation summary.
- `reports/proposal_checks/`: Whole-text against localized sentiment, bootstrap intervals, and the error analysis of the class-weighted proposed model.
- `reports/figures/`: Confusion matrices, sentiment visualizations, and comparison charts.

These files allow us to inspect the results without rerunning every experiment.

## 14. Limitations

- Sarcasm that depends on context, world knowledge, or the author's intent cannot be recovered from word and sentiment features alone.
- The localized sentiment range grows with tweet length (correlation 0.44 in notebook 01). The models do not correct for this.
- Classifier hyperparameters other than class weighting are not tuned.
- The error analysis in notebook 07 uses the test labels and 40 tweets checked by the authors without an agreement score, so it explains the results and does not prove a cause.
- Differences between feature sets are small compared with the variation between data splits (notebook 05), so they should be read with caution.

## 15. References

Abu Farha, I., Oprea, S. V., Wilson, S., and Magdy, W. (2022). "SemEval-2022 Task 6: iSarcasmEval, Intended Sarcasm Detection in English and Arabic." *Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022)*, pp. 802–814. Association for Computational Linguistics. Seattle, United States. https://aclanthology.org/2022.semeval-1.111

Hutto, C. J., and Gilbert, E. (2014). "VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text." Proceedings of the International AAAI Conference on Web and Social Media (ICWSM).

Riloff, E., et al. (2013). "Sarcasm as Contrast between a Positive Sentiment and Negative Situation." Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing (EMNLP).

Van Hee, C., Lefever, E., and Hoste, V. (2018). "Exploring the Fine-Grained Analysis and Automatic Detection of Irony on Twitter." Language Resources and Evaluation.

These references provide background for sentiment analysis, sentiment incongruity, polarity-based feature engineering, and the benchmark dataset.

## 16. Project Status

Completed:

- Dataset exploration and validation
- Baseline implementations
- Sentiment and linguistic feature extraction
- Proposed model and ablation experiments
- Validation and official test evaluation
- Error analysis
- Sliding-window segmentation experiment
- Class-weighting experiment with cross-validation
- Experimental result exports and visualizations

The final academic report and team contribution documentation are pending.

The project is intended for educational and research purposes.

Dataset Attribution: This project uses the English iSarcasmEval dataset provided by Abu Farha et al. (2022). The original dataset repository is available at https://github.com/iabufarha/iSarcasmEval. The accompanying license notice is preserved in LICENSE-DATA.
