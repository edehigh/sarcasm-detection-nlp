# Findings

Working title: *What limits lightweight intended-sarcasm detection? Ranking
quality and class share, not decision rules or sentiment cues.*

All numbers are for iSarcasmEval English Subtask A. F1 is for the sarcastic
class. "CV" is repeated stratified 5-fold cross-validation on the training
set (15 splits). Source of every number: `research/research-log.md`,
`research/results/`, and `reports/frozen_encoders/`.

## Current understanding

1. **A frozen-encoder method works within the compute limit.** Averaging two
   class-weighted Logistic Regression heads on mean-pooled embeddings from two
   frozen Twitter-pretrained encoders (BERTweet, Twitter RoBERTa) gives test F1
   0.3732 (95% bootstrap interval 0.3284 to 0.4162). The best lexical model
   gives 0.3034 and the TF-IDF baseline 0.2904. The gain over the lexical model
   is +0.0696 (interval +0.0219 to +0.1177). No fine-tuning, no GPU, about 50 s
   of CPU time to embed all 4,867 tweets with both encoders.
2. **Domain pretraining matters; task supervision does not.** In CV, the three
   Twitter encoders score ROC AUC 0.7378 (sentiment labels), 0.7481 (no
   labels) and 0.7399 (irony labels). A general sentence encoder scores
   0.6265, below the lexical model (0.6388).
3. **Encoders make different errors.** Each Twitter encoder alone reaches
   about 0.74. The average of two reaches 0.7661 and of three 0.7718, better in
   15 of 15 splits.
4. **Decision rules do not transfer.** Threshold tuning adds up to +0.0625 F1
   in CV and changes test F1 by -0.0131 on average. A label-free shift-aware
   threshold (EM class-share estimate) was worse than doing nothing, because
   the estimate is too noisy (standard deviation 0.08 to 0.10).
5. **Class share explains the validation-test gap for lexical models.** One
   fixed classifier scores F1 0.43 at a 25% share and 0.29 at 14.3%. Converting
   CV rates to the test share predicts test F1 within 0.022 (B0: 0.2681
   predicted, 0.2904 measured; LEX: 0.2886 predicted, 0.3034 measured).
6. **Sentiment cues and rephrase supervision do not help.** VADER features:
   +0.0047 AUC (10/15). Author rephrases as hard negatives: -0.0075 AUC (3/15).
   Paired contrast lexicon from rephrases: +0.0030 (9/15).

## Patterns

- Every gain that survived the test set came from better ranking (ROC AUC).
  Every gain that came from moving the decision boundary vanished.
- Hand-built knowledge about sarcasm (sentiment contrast, rephrase pairs)
  added nothing. General knowledge of how people write tweets added a lot.

## Lessons and constraints

- Select on ROC AUC, not F1, when the class share differs between training
  and test data.
- Encoder heads need strong regularisation: C between 0.001 and 0.003.
  C=0.01 costs 0.01 AUC; C=1 costs 0.05.
- Fusing lexical and encoder probabilities gives no gain (+0.002 AUC).
- Rephrases are written on request in a plain style. A model trained on them
  learns "plain style = not sarcastic", which does not help on real tweets.
- NB-SVM scaling and word bigrams hurt on this data.
- The first validation run of notebook 06 reproduced the research numbers;
  E2 and E4 moved by under 0.003 F1 because of the stricter solver tolerance.

## Open questions

- Encoder test AUC is 0.03 to 0.06 below CV AUC (E3: 0.7481 to 0.6871). The
  test data was collected differently. Which property of the test tweets
  causes the drop is not known.
- The irony-trained encoder is the only one that keeps its AUC on the test
  set (0.7399 both). One data set, one run: could be chance.
- Not tested in the course virtual environment. `torch` and `transformers`
  may be missing there.
- Results are from one data set and one language.

## Abstract-level summary

On iSarcasmEval English Subtask A, we study what a CPU-only system can do.
Sentiment-incongruity features, author-rephrase supervision and threshold
tuning give no gain on the test set. The share of sarcastic tweets (25.0% in
training, 14.3% in test) accounts for the validation-test gap of lexical
models. Frozen Twitter-pretrained encoders with a linear head raise test F1
from 0.3034 to 0.3732 in under one minute of CPU embedding time, above the
organisers' fine-tuned BERT baseline (0.348).
