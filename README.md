# sarcasm-detection-nlp
Sarcasm detection using localized sentiment incongruity and linguistic features

# Sarcasm Detection Using Sentiment Incongruity and Linguistic Features

An NLP project investigating sarcasm detection in English tweets using TF-IDF, VADER sentiment analysis, localized sentiment incongruity, linguistic features, and traditional machine-learning classifiers.

## 1. Project Overview

This project investigates whether localized sentiment incongruity and linguistic features can improve binary sarcasm detection.

The system classifies each tweet as:

- `0` — Non-sarcastic
- `1` — Sarcastic

We compare conventional machine-learning baselines against sentiment-enhanced models and examine the effect of non-overlapping versus sliding-window sentiment segmentation.

## 2. Dataset

The dataset is obtained from the iSarcasmEval shared task introduced by Abu Farha et al. (2022). We use the English dataset from Subtask A.

The repository contains:

| File | Description | Records |
|---|---|---:|
| `data/raw/train.En.csv` | Original training dataset after removing one empty tweet | 3,467 |
| `data/raw/task_A_En_test.csv` | Official English test dataset | 1,400 |

The original training dataset is split into:

- Training: 2,773 tweets (80%)
- Validation: 694 tweets (20%)

We use stratified splitting with `random_state=42`.

For final evaluation, models are retrained on all 3,467 usable training tweets and evaluated on the official test dataset.

The official test data is not used for model training or hyperparameter selection.

## 3. Project Structure

```text
sarcasm-detection-nlp/
├── data/
│   └── raw/
│       ├── train.En.csv
│       └── task_A_En_test.csv
├── notebooks/
│   ├── 00_environment_check.ipynb
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_loading.ipynb
│   ├── 03_test_evaluation.ipynb
│   └── 04_sliding_window_experiment.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── sentiment_features.py
│   └── linguistic_features.py
├── reports/
│   ├── figures/
│   │   ├── sliding_window/
│   │   └── test_evaluation/
│   ├── validation/
│   │   └── validation_metrics.csv
│   ├── test_evaluation/
│   │   ├── test_metrics.csv
│   │   ├── validation_test_comparison.csv
│   │   ├── experimental_findings.txt
│   │   └── error_analysis/
│   └── sliding_window/
│       ├── sliding_window_metrics.csv
│       └── segmentation_comparison.csv
├── .gitignore
├── README.md
└── requirements.txt
```

The `src/` directory contains reusable implementation functions. The notebooks handle data exploration, model training, evaluation, and visualizations.

## 4. Requirements

The project was developed using Python 3.12 and the following packages:

| Package | Version | Purpose |
|---|---|---|
| NumPy | 2.5.1 | Numerical feature arrays |
| SciPy | 1.18.0 | Sparse feature matrices |
| scikit-learn | 1.9.0 | Machine-learning models and evaluation |
| NLTK | 3.10.2 | VADER sentiment analysis |
| Matplotlib | 3.11.1 | Data visualization |
| ipykernel | 7.3.0 | Jupyter notebook execution |

The dependencies are listed in `requirements.txt`.

## 5. Installation and Environment Setup

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd sarcasm-detection-nlp
```

Replace `<repository-url>` with the actual GitHub repository URL.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Download the VADER lexicon

VADER requires an additional NLTK data resource:

```bash
python -m nltk.downloader vader_lexicon
```

### Step 6: Configure Jupyter

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name sarcasm-nlp --display-name "Python (Sarcasm NLP)"
```

Open the notebooks in PyCharm, VS Code, or Jupyter and select the registered kernel.

## 6. Implementation

### 6.1 Data Loading

The `src/data_loader.py` module loads CSV files, extracts tweet text and binary labels, and excludes empty tweets.

Python's built-in `csv` module is used instead of Pandas.

### 6.2 TF-IDF Features

Tweets are converted into numerical representations using scikit-learn's `TfidfVectorizer`.

The vocabulary is learned exclusively from the training data.

The final training vocabulary contains 10,469 unique terms.

### 6.3 VADER Sentiment Features

We use VADER to obtain compound sentiment scores.

The whole-text sentiment baseline uses four VADER scores:

- Negative
- Neutral
- Positive
- Compound

### 6.4 Localized Sentiment Features

We calculate two features from local text segments:

**Sentiment range**

The difference between the maximum and minimum segment-level compound scores:

\[
R = \max_i(s_i)-\min_i(s_i)
\]

**Polarity contrast**

A binary feature indicating whether both positive and negative segment-level sentiment occur:

\[
C =
\begin{cases}
1, & \max_i(s_i)\geq 0.05 \text{ and } \min_i(s_i)\leq -0.05\\
0, & \text{otherwise}
\end{cases}
\]

Here, \(s_i\) represents the VADER compound score for segment \(i\).

These features adapt established sentiment-incongruity and polarity-based feature-engineering ideas.

### 6.5 Segmentation Strategies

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

### 6.6 Linguistic Features

Four count-based linguistic features are extracted:

1. Number of exclamation marks
2. Number of question marks
3. Number of predefined negation words
4. Number of predefined intensifiers

These features are combined with TF-IDF and localized sentiment features.

## 7. Evaluated Models

Nine model configurations are evaluated:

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

Logistic Regression uses `max_iter=1000` and `random_state=42`.

## 8. Running the Experiments

Run the notebooks in numerical order:

| Notebook | Purpose |
|---|---|
| `00_environment_check.ipynb` | Verify Python environment and dependencies |
| `01_dataset_exploration.ipynb` | Explore the dataset and class distribution |
| `02_data_loading.ipynb` | Load data, extract features, train models, and evaluate on validation data |
| `03_test_evaluation.ipynb` | Retrain models using the complete training dataset and evaluate on the official test dataset |
| `04_sliding_window_experiment.ipynb` | Compare non-overlapping and sliding-window segmentation using validation and official test data |

**Important:** The notebooks expect to be executed from the `notebooks/` directory because project paths are resolved relative to the notebook working directory.

If a notebook reports that it cannot import `src`, confirm that its working directory is configured correctly and that the project root is available on the Python import path.

## 9. Evaluation Metrics

We report:

- Accuracy
- Precision for the sarcastic class
- Recall for the sarcastic class
- F1 score for the sarcastic class
- Macro-averaged F1

Confusion matrices are also used to analyze classification errors.

Because the dataset is imbalanced, sarcastic-class F1 and macro-F1 are important for interpreting performance.

## 10. Official Test Results

| Model | Sarcastic F1 | Macro-F1 |
|---|---:|---:|
| Majority Class | 0.0000 | 0.4615 |
| TF-IDF + Logistic Regression | 0.0660 | 0.4948 |
| TF-IDF + Multinomial NB | 0.0000 | 0.4615 |
| TF-IDF + Linear SVM | **0.2310** | **0.5549** |
| TF-IDF + Whole-Text VADER + LR | 0.0657 | 0.4944 |
| Proposed Model | 0.0822 | 0.5022 |
| Ablation 1 | 0.0566 | 0.4897 |
| Ablation 2 | 0.0826 | 0.5026 |
| Sliding-Window Proposed Model | 0.0826 | 0.5026 |

The Linear SVM baseline achieves the highest sarcastic-class F1 score.

The proposed model improves slightly over the TF-IDF + Logistic Regression baseline, but its recall remains low.

The sliding-window experiment shows negligible improvement over non-overlapping segmentation on the official test dataset.

## 11. Saved Results

Experimental outputs are organized under `reports/`.

- `reports/validation/`: Validation metrics.
- `reports/test_evaluation/`: Official test metrics, comparisons, findings, and error analysis.
- `reports/sliding_window/`: Sliding-window metrics and segmentation comparisons.
- `reports/figures/`: Confusion matrices, sentiment visualizations, and comparison charts.

These files allow us to inspect the results without rerunning every experiment.

## 12. References

Hutto, C. J., and Gilbert, E. (2014). "VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text." Proceedings of the International AAAI Conference on Web and Social Media (ICWSM).

Riloff, E., et al. (2013). "Sarcasm as Contrast between a Positive Sentiment and Negative Situation." Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing (EMNLP).

Van Hee, C., Lefever, E., and Hoste, V. (2018). "Exploring the Fine-Grained Analysis and Automatic Detection of Irony on Twitter." Language Resources and Evaluation.

Abu Farha, I., Oprea, S. V., Wilson, S., and Magdy, W. (2022). "SemEval-2022 Task 6: iSarcasmEval, Intended Sarcasm Detection in English and Arabic." *Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022)*, pp. 802–814. Association for Computational Linguistics. Seattle, United States. https://aclanthology.org/2022.semeval-1.111

These references provide background for sentiment analysis, sentiment incongruity, polarity-based feature engineering, window-based NLP processing, and the benchmark dataset.

## 13. Current Project Status

Completed:

- Dataset exploration and validation
- Baseline implementations
- Sentiment and linguistic feature extraction
- Proposed model and ablation experiments
- Validation and official test evaluation
- Error analysis
- Sliding-window segmentation experiment
- Experimental result exports and visualizations

The final academic report and team contribution documentation are pending.

## 14. Reproducibility Notes

- Training/validation split uses `random_state=42`.
- The original training and official test datasets are kept separate.
- TF-IDF is fitted only on training data.
- Model configurations are kept consistent when comparing segmentation strategies.
- The same evaluation metrics are used across models.
- Results are saved as CSV files and figures for inspection.

The project is intended for educational and research purposes.

Dataset Attribution: This project uses the English iSarcasmEval dataset provided by Abu Farha et al. (2022). The original dataset repository is available at https://github.com/iabufarha/iSarcasmEval. The accompanying license notice is preserved in LICENSE-DATA.