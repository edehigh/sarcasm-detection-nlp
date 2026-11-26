# Literature notes

Collected by a literature search on 2026-11-21. "Read" means the paper text
was read. "Abstract" means only the abstract or metadata was checked.

## Task and data

- Abu Farha et al. 2022, SemEval-2022 Task 6 iSarcasmEval (read).
  https://aclanthology.org/2022.semeval-1.111/
  English Subtask A test F1 (sarcastic): top team 0.605, baseline-bert 0.348,
  baseline-svm 0.275. States that the 867 rephrases "can be used as additional
  non-sarcastic examples", and both organiser baselines did so. English test
  data was collected differently from the English training data (section 3.3).

## Earlier use of the author rephrases

- CS-UM6P (read). https://arxiv.org/abs/2206.08415
  Only real ablation. Transformers with and without rephrases as negatives:
  best test F1 0.3605 -> 0.3833, but 3 of 9 settings got worse.
- stce, rank 1 (read). https://aclanthology.org/2022.semeval-1.113/
  Built a word list of adjectives and adverbs from tweet/rephrase differences
  and appended the words to the transformer input. No clean ablation.
- I2C (read). https://aclanthology.org/2022.semeval-1.122/
  Tweet-vs-rephrase training set. Validation F1 rose to 0.60 (LinearSVC) and
  0.86 (BERT). Official test F1 0.2451. Validation with rephrases overstates.
- R2D2 (read). https://aclanthology.org/2022.semeval-1.143/ Siamese network on
  pairs, Subtask C only.

## Classical (non-transformer) results on the English Subtask A test set

| System | Method | F1 sarcastic | Status |
|---|---|---|---|
| LISACTeam https://aclanthology.org/2022.semeval-1.139/ | LinearSVC, word 1-3-gram counts | 0.3508 | unofficial, post-hoc |
| LISACTeam | Logistic Regression | 0.3076 | unofficial |
| Amrita_CEN https://aclanthology.org/2022.semeval-1.115/ | TF-IDF + SMOTE + Random Forest | 0.308 | official, rank 23 |
| baseline-svm (task paper) | TF-IDF + polynomial SVM | 0.275 | organiser baseline |
| ISD https://aclanthology.org/2022.semeval-1.129/ | XGBoost, 10 manual features | 0.2403 | official, rank 32 |
| DUCS https://aclanthology.org/2022.semeval-1.141/ | SVM with augmentation | 0.2258 | unofficial |
| JCT https://aclanthology.org/2022.semeval-1.145/ | TF-IDF + SMOTE + SVC | 0.184 | official, rank 40 |

JCT scored 0.40-0.43 on validation and 0.184 on test.

## Train/test mismatch

No paper analyses it as a distribution shift. Pieces:

- JCT Tables 1-2: train 25.008% sarcastic, test 14.286%. Mean characters:
  train 100.27 (sarcastic) / 105.84 (non-sarcastic); test 119.14 / 82.52.
- DUCS: "In the test dataset only 18 sarcastic sentences had emojis."
- Missing mentions, URLs and hashtags in the test inputs: not documented in
  any Task 6 paper (our own observation).

## Method references

- Saerens, Latinne, Decaestecker 2002, EM prior-shift correction (abstract).
  https://doi.org/10.1162/089976602753284446
- Lipton, Elkan, Narayanaswamy 2014, optimal F1 thresholding (abstract).
  https://arxiv.org/abs/1402.1892
- Lipton, Wang, Smola 2018, black-box label-shift estimation (abstract).
  https://arxiv.org/abs/1802.03916
- Mohammad, Kiritchenko, Zhu 2013, character n-grams for tweets (read).
  https://aclanthology.org/S13-2053/
- Ptacek, Habernal, Hong 2014, character n-grams for Twitter sarcasm (read).
  https://aclanthology.org/C14-1022/

## Open

- Source of the English non-sarcastic test tweets.
- Whether any post-2022 paper uses rephrase pairs contrastively.
