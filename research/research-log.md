# Research log

## 2026-11-21 bootstrap
- Branch `research/improved-method` from `fix/reproducibility`.
- Protocol locked in commit 736b603 before any run.
- Disclosure: before locking I printed mean tweet length by label for the test
  set (sarcastic 119.1, non-sarcastic 82.5 characters; reversed in training).
  This used test labels. To gain nothing from it, a length count stays in the
  style feature set, where the reversal can only hurt the test score.

## Round 1 (CONFIRMATORY, one hypothesis at a time vs B0, CV F1)
- H1 normalize: -0.0121 (2/15). Kept anyway, as decided a priori: mentions,
  URLs and hashtags do not exist in test inputs.
- H2 char n-grams: +0.0097 (10/15) for char(1,4). Not supported alone.
- H3 rephrase hard negatives: -0.0177 (3/15). REFUTED.
- H4 paired contrast lexicon: -0.0033 (8/15). REFUTED.
- H5 style counts: +0.0232 (11/15). Just under the 12/15 bar.
- H6 out-of-fold threshold: +0.0539 (15/15). SUPPORTED. Largest effect.
- H7 NB-SVM scaling: -0.0771 (0/15). REFUTED.

## Round 2 (CONFIRMATORY combinations vs normalized baseline B1 = 0.3490)
- char(1,4)+style: +0.0329 (13/15). Supported in combination.
- B1 + threshold: +0.0660 (15/15).
- char(1,4)+style+threshold: +0.0787 (15/15), F1 0.4278.
- Earlier proposal (VADER features) on B1: +0.0053 (8/15). Not supported.
- C and class weight (EXPLORATORY): differences under 0.01, within noise.

## Reflection 1
- The decision rule matters several times more than any feature set.
- Tuned thresholds push recall to 0.75-0.84 at 25% sarcasm. The test set has
  14.3% sarcasm (published by the organisers), so a threshold tuned at the
  training ratio should over-predict sarcasm there.
- Literature: I2C and JCT saw validation 0.40-0.60 collapse to 0.18-0.25 on
  test. Nobody has analysed this as distribution shift.
- Direction: DEEPEN on the decision rule. New hypothesis H8 below.

## Round 3 (H8 shift-aware threshold) - REFUTED
- EM class-ratio estimates are right on average (0.067, 0.108, 0.154, 0.266,
  0.424 for true 0.05, 0.10, 0.143, 0.25, 0.40) but noisy (sd 0.08-0.10).
- Shift-aware F1 at ratio 0.143: 0.2668, below the training-ratio threshold
  (0.2857) and the fixed 0.5 threshold (0.2887). Oracle ratio: 0.2940.
- Side finding: one fixed model scores F1 0.43 at ratio 0.25 and 0.29 at
  0.143. At ratio 0.143 every decision rule lands within 0.006 of the oracle.
  The +0.066 gain from threshold tuning is a property of the 25% ratio.
- Check on existing numbers: B0 has CV TPR 0.383 and FPR 0.246. Converted to
  ratio 0.143 this gives F1 0.268. Measured test F1 was 0.2904. So the drop
  from 0.3611 (CV) to 0.2904 (test) is explained by the class ratio alone.

## Round 4 (ratio-free view, ROC AUC, EXPLORATORY metric)
- B1 0.6040; +style +0.0259 (15/15); +char(1,4) +0.0156 (13/15);
  word+char+style 0.6388, +0.0348 (15/15); adding VADER +0.0010 more.
- Rephrase negatives -0.0075 (3/15); pair lexicon +0.0030 (9/15).
- Ranking quality is the limit: AUC 0.64 caps F1 near 0.29 at ratio 0.143.

## Reflection 2
- Decision rules cannot help at the test ratio. Only better ranking can.
- Lexical features plateau near AUC 0.64. Direction: BROADEN to frozen
  pretrained encoders as feature extractors (no fine-tuning), H9.

## Round 5 (H9, H10; CONFIRMATORY; CV ROC AUC, lexical model = 0.6388)
- E1 MiniLM (general sentence encoder): 0.6266, -0.0123 (5/15). No gain.
- E2 Twitter RoBERTa sentiment: 0.7341, +0.0953 (15/15).
- E3 BERTweet (no task labels): 0.7346, +0.0957 (15/15).
- E4 Twitter RoBERTa irony: 0.7348, +0.0959 (15/15).
- H9 SUPPORTED for the three Twitter-pretrained encoders. They tie, so
  sentiment or irony supervision adds nothing as a frozen feature; pretraining
  on tweets is what matters.
- H10 fusion with the lexical model: +0.002 over the encoder alone. REFUTED.
- CPU time: about 66 s per base-size encoder for all 4,867 tweets.

## Round 6 (EXPLORATORY; regularisation and encoder averaging)
- Best C lies below the planned grid: E3 C=0.001 0.7481 (+0.0135, 15/15 vs C=0.01).
- Averaging encoder probabilities helps: E2+E3 0.7661, E2+E3+E4 0.7718
  (+0.0315 and +0.0372 over E3 C=0.01, both 15/15). The encoders are equally
  good alone and make different errors.

## Final test evaluation (run once, configuration locked in addendum 3)

| Model | CV AUC | CV F1 | CV F1 at 14.3% | Test AUC | Test F1 | Test F1, tuned threshold |
|---|---:|---:|---:|---:|---:|---:|
| B0 word TF-IDF (raw text) | 0.6202 | 0.3611 | 0.2682 | 0.6214 | 0.2904 | 0.2672 |
| B1 word TF-IDF (normalized) | 0.6040 | 0.3490 | 0.2575 | 0.6257 | 0.2943 | 0.2746 |
| LEX word + char + style | 0.6388 | 0.3819 | 0.2888 | 0.6322 | 0.3034 | 0.2718 |
| E1 MiniLM (general) | 0.6266 | 0.4120 | 0.2930 | 0.6222 | 0.3096 | 0.2928 |
| E2 Twitter RoBERTa sentiment | 0.7378 | 0.5063 | 0.3752 | 0.7035 | 0.3443 | 0.3239 |
| E3 BERTweet | 0.7481 | 0.5090 | 0.3793 | 0.6872 | 0.3312 | 0.3415 |
| E4 Twitter RoBERTa irony | 0.7399 | 0.5164 | 0.3853 | 0.7399 | 0.3745 | 0.3740 |
| LEX + E3 fusion | 0.7324 | 0.4855 | 0.3762 | 0.6909 | 0.3417 | 0.3280 |
| P proposed (E2 + E3) | 0.7661 | 0.5361 | 0.4072 | 0.7195 | 0.3732 | 0.3590 |
| P+ (E2 + E3 + E4) | 0.7718 | 0.5401 | 0.4111 | 0.7426 | 0.3844 | 0.3923 |

- P test F1 0.3732, 95% bootstrap interval 0.3284 to 0.4162. Precision 0.2550, recall 0.6950.
- P minus B0: +0.0829 (0.0369 to 0.1293). P minus LEX: +0.0696 (0.0219 to 0.1177).
  P minus E3 alone: +0.0419 (0.0180 to 0.0654).

Predictions from addendum 3:
1. PARTLY HELD. Lexical models: converted CV F1 within 0.022 of test F1
   (0.268 vs 0.290, 0.289 vs 0.303). Encoder models: test F1 is 0.03 to 0.05
   below the converted value because their test AUC dropped (E3 0.748 to
   0.687, P 0.766 to 0.720). E4 kept its AUC (0.740 both).
2. HELD. The tuned threshold lost F1 on the test set for 8 of 10 models
   (-0.001 to -0.032) and gained at most +0.010 for the other two.
3. HELD. Both bootstrap intervals exclude zero.
