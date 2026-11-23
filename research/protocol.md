# Research protocol (locked before any experiment on this branch)

## Question

Can a lightweight model (CPU only, scikit-learn and NLTK, under one hour)
detect intended sarcasm on iSarcasmEval English Subtask A better than a
class-weighted TF-IDF Logistic Regression, and why?

## Starting point (branch `fix/reproducibility`)

- Reference baseline B0: class-weighted Logistic Regression on word TF-IDF.
  Cross-validation F1 (sarcastic class) 0.3611. Test F1 0.2904.
- Earlier proposed features (localized VADER + 4 linguistic counts) on the
  same classifier: test F1 0.3231, no reliable cross-validation gain from the
  localized VADER part.

## Observations made before locking (labels of the test set not used)

- The training file holds a `rephrase` column: for each of the 867 sarcastic
  tweets, the author wrote a non-sarcastic version of the same message.
- Test inputs contain no URLs, no @mentions and no hashtags. Training inputs
  do (URLs 7.8%, mentions 16.2%, hashtags 11.0% of tweets).

## Evaluation rules

- Selection metric: F1 of the sarcastic class.
- Selection data: repeated stratified 5-fold cross-validation on the training
  set, 3 repeats, 15 splits, `random_state=42` (same splits as notebook 05).
- A change is "supported" when the mean F1 gain over its comparison is
  positive and it wins in at least 12 of the 15 splits.
- Anything fitted from data (vocabulary, lexicons, scalers, thresholds,
  rephrase examples) is fitted inside the training part of each split only.
  Rephrases of held-out tweets are never used for training.
- The official test set is not used for any choice. The final configuration
  is fixed from cross-validation, then evaluated on the test set once,
  together with B0 and the planned ablations.
- All runs: CPU, deterministic seeds, same classifier settings as
  `src/models.py`.

## Hypotheses

- H1 format alignment. Replacing URLs and @mentions with placeholder removal
  and dropping the `#` sign makes training text look like test text. It should
  not hurt cross-validation F1, and it removes cues that do not exist at test
  time. Decided a priori; cross-validation only checks for harm.
- H2 character n-grams. Sarcasm on Twitter is carried by spelling and
  punctuation style (elongation, capitals, emoji, quotes). Character n-gram
  TF-IDF should beat word TF-IDF alone.
- H3 rephrase hard negatives. Adding each author's literal rephrase as a
  non-sarcastic training example gives pairs with the same topic and opposite
  label. The classifier should then rely less on topic words and more on
  sarcasm markers. Prediction: higher F1, mostly through higher precision.
- H4 paired contrast lexicon. Words that authors drop or add when rewriting a
  sarcastic tweet literally mark sarcasm. A lexicon of paired log-odds scores
  built from (tweet, rephrase) pairs, summed per tweet, should add signal
  beyond TF-IDF.
- H5 style features. Scaled counts of capitals, elongated words, emoji,
  quotes, ellipses, interjections and punctuation runs should add a small
  consistent gain, as the 4 linguistic counts did.
- H6 threshold selection. Choosing the decision threshold from out-of-fold
  training predictions should beat the fixed 0.5 threshold.
- H7 NB-SVM style log-count-ratio scaling (Wang and Manning 2012) should beat
  plain TF-IDF for these short texts.

## Planned ablations for the final model

Each added component removed in turn, on cross-validation and on the test set.

## Labels

Results from the list above are CONFIRMATORY. Anything added later is
EXPLORATORY and is marked as such.

## Addendum 1 (locked before round 3; EXPLORATORY origin, tested as stated)

- H8 shift-aware threshold. The class ratio differs between training and
  deployment data. A threshold tuned at the training ratio is then wrong.
  Method: (1) get out-of-fold scores on training data, (2) calibrate them with
  a sigmoid, (3) estimate the class ratio of the unlabeled target inputs with
  the EM procedure of Saerens et al. 2002, (4) choose the threshold that
  maximises F1 on the out-of-fold scores after re-weighting them to the
  estimated ratio. No target labels are used.
- Test of H8: in each cross-validation split, resample the held-out fold to
  sarcasm ratios 0.05, 0.10, 0.143, 0.25, 0.40 (5 random draws each) and
  compare F1 of: fixed 0.5 threshold, threshold tuned at the training ratio,
  shift-aware threshold, and an oracle that is told the true ratio.
- Prediction: shift-aware beats the training-ratio threshold when the target
  ratio is below 0.25, and matches it at 0.25.
- Fixed feature configuration for round 3 and for the final model, chosen from
  round 2 as the planned combination: normalize + word TF-IDF + char(1,4)
  TF-IDF + style counts, C=1.

## Addendum 2 (locked before round 5)

- Selection metric from here on: ROC AUC on the 15 cross-validation splits.
  Reason: round 3 showed that F1 at the training class ratio rewards decision
  rules that do not transfer to another ratio. AUC does not depend on the
  ratio. F1 is still the reported metric.
- H9 frozen encoder features. Mean-pooled embeddings from a frozen pretrained
  encoder, fed to class-weighted Logistic Regression, should rank tweets
  better than lexical features (AUC above 0.6388). No fine-tuning, CPU only.
  Candidates, fixed in advance:
  E1 `sentence-transformers/all-MiniLM-L6-v2`,
  E2 `cardiffnlp/twitter-roberta-base-sentiment-latest`,
  E3 `vinai/bertweet-base`,
  E4 `cardiffnlp/twitter-roberta-base-irony` (trained on SemEval-2018 irony
  labels, so it counts as external labeled data and is reported separately).
  Regularisation C from {0.01, 0.1, 1} by cross-validation AUC.
- H10 fusion. Averaging the probabilities of the lexical model
  (word + char(1,4) + style) and the best encoder model should beat both.
- Compute budget: embedding all 4,867 tweets must take under 15 minutes on a
  laptop CPU.
- Final test evaluation (once): decision rule is class-weighted Logistic
  Regression at the 0.5 threshold, as in all earlier results. The tuned
  threshold is reported next to it, with the prediction that it gives no gain
  on the test set (within 0.01 F1).

## Addendum 3 (final configuration, locked before the single test evaluation)

- Proposed method P: average of the probabilities of two class-weighted
  Logistic Regression heads (C=0.003) on standardized mean-pooled embeddings
  from two frozen Twitter-pretrained encoders, E2 and E3. Text is normalized
  first. Decision threshold 0.5. P uses no sarcasm or irony labels beyond the
  task training set.
- Variant P+: P plus E4 (three encoders). Reported separately because E4 was
  trained on SemEval-2018 irony labels.
- Reported next to P on the test set, all fixed now:
  B0 word TF-IDF on raw text; B1 word TF-IDF normalized;
  LEX word + char(1,4) + style; E1 C=0.01; E2 C=0.003; E3 C=0.001; E4 C=0.003;
  LEX + E3 fusion; P; P+.
- Each is reported at the 0.5 threshold and at a threshold tuned on
  out-of-fold training predictions.
- Predictions written before the test run:
  1. Test F1 of each model is close to its cross-validation F1 converted to
     the 14.3% class ratio: B0 0.268, LEX 0.289, E3 0.379, P 0.407, P+ 0.411.
  2. The tuned threshold gives no gain on the test set (within 0.01 F1), even
     though it gives +0.04 to +0.07 in cross-validation.
  3. P beats LEX and B0 on the test set; a paired bootstrap interval for the
     F1 difference excludes zero.
- Risk noted: the test data was collected differently from the training data,
  so prediction 1 can fail if the ranking quality itself changes.

## Addendum 4 (six additions, locked before any of them is run)

The method P and all its settings stay as locked in addendum 3. Nothing is
re-tuned. Scripts live in `research/experiments/`.

- A1 second data set (CONFIRMATORY). SemEval-2018 Task 3 Subtask A, irony
  detection in tweets: 3,834 training tweets (49.8% ironic), 784 test tweets
  (39.7% ironic). Same pipeline, same C values, same 15-split protocol, test
  set evaluated once. Encoder E4 is excluded because it was trained on this
  data set. Predictions:
  1. E2 and E3 beat LEX on CV AUC and test F1; E1 does not beat LEX.
  2. P (E2 + E3) beats E2 and E3 alone on CV AUC.
  3. VADER features give no reliable gain over B1 (fewer than 12 of 15 splits).
  4. CV F1 converted to the test class share lies within 0.03 of test F1 for
     B0 and LEX.
  5. Threshold tuning changes test F1 by less than 0.01.
- A2 results by sarcasm type (EXPLORATORY, training data only). Recall of LEX
  and P for each of the six annotated types, from cross-validation held-out
  predictions. No prediction.
- A3 why encoder ranking drops on the test set (EXPLORATORY, POST-HOC, uses
  test labels). Checks: (a) TPR and FPR of P in CV and on test; (b) how well a
  classifier separates training from test tweets, per class; (c) relation
  between tweet length and P's score in training and test data. This cannot
  change any reported result.
- A4 fine-tuned reference (CONFIRMATORY recipe, fixed now). BERTweet with a
  classification head, fine-tuned end to end: 4 epochs, batch size 16,
  learning rate 2e-5, linear warm-up 10%, maximum length 128, class-weighted
  loss, seeds 42, 43, 44, no model selection, final-epoch weights. Reported:
  test F1 and AUC per seed, wall time, device. Purpose: show what the frozen
  method gives up. Prediction: mean test F1 within 0.05 of P, at more than 10
  times the compute.
- A5 learning curve (EXPLORATORY). CV AUC of LEX, E3 and P when the training
  part of each split is cut to 10%, 25%, 50%, 75% and 100%.
- A6 Subtask C (CONFIRMATORY). For a pair (sarcastic text, rephrase), choose
  the text with the higher P probability. Model trained on Subtask A training
  tweets only, no rephrases. Reported: accuracy on held-out training pairs in
  cross-validation and on the official Subtask C test set (200 pairs), once.
  Also LEX for comparison. Prediction: P above LEX, both above 0.5.

## Addendum 5 (checks owed to the submitted proposal, locked before any is run)

The group's submitted proposal was read on 2026-11-23. It promises three things
that the repository does not yet contain. They are run in
`notebooks/07_proposal_checks.ipynb`, with `scikit-learn` and `nltk` only.
No model or setting is re-tuned.

- C1 whole-text against localized sentiment, with class weighting
  (CONFIRMATORY). The proposal's baseline 5 exists "to investigate whether
  localized sentiment incongruity offers an advantage over general sentiment
  information". Notebook 05 has no class-weighted whole-text VADER row.
  Added: class-weighted Logistic Regression on TF-IDF + whole-text VADER,
  same validation split, same 15 cross-validation splits, test set once.
  Prediction: localized VADER beats whole-text VADER in fewer than 12 of the
  15 splits.
- C2 paired bootstrap on the test set (POST-HOC, 10,000 resamples, seed 42)
  for the class-weighted Logistic Regression rows that notebook 05 already
  reports: Proposed - TF-IDF, + Localized VADER - TF-IDF,
  + Linguistic - TF-IDF, + Localized VADER - + Whole-text VADER.
  This changes no reported score. Prediction: the interval for
  localized - whole-text includes zero.
- C3 error analysis of the class-weighted proposed model on the test set
  (EXPLORATORY, POST-HOC, uses test labels). The proposal promises to "look
  at cases where the model makes mistakes, especially when sarcasm depends on
  context or culture".
  (a) ROC AUC of each localized sentiment feature used alone, on training and
      test data.
  (b) Every tweet is put in one of four groups by what VADER sees in its
      4-token chunks: no sentiment, positive only, negative only, both.
      Reported per group: share of sarcastic tweets, recall, false positive
      rate.
  (c) 40 false negatives drawn at random (seed 42) are read by hand and put in
      one of four groups: contradiction visible in the words; positive wording
      about a bad situation that needs world knowledge; needs outside context
      such as a person, an event or a cultural reference; other or unclear.
      Limitation: the labels are assigned once, with no second annotator.
      The labels are saved next to the tweets so that they can be checked.
