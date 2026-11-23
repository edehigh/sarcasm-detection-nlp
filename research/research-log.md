# Research log

## 2026-11-21 setup
- Branch `research/improved-method` from `fix/reproducibility`.
- Protocol locked in commit 736b603 before any run.
- Disclosure: before locking I printed mean tweet length by label for the test
  set (sarcastic 119.1, non-sarcastic 82.5 characters; reversed in training).
  This used test labels. To gain nothing from it, a length count stays in the
  style feature set, where the reversal can only hurt the test score.

## Round 1 (confirmatory, one hypothesis at a time vs B0, CV F1)
- H1 normalize: -0.0121 (2/15). Kept anyway, as decided a priori: mentions,
  URLs and hashtags do not exist in test inputs.
- H2 char n-grams: +0.0097 (10/15) for char(1,4). Not supported alone.
- H3 rephrase hard negatives: -0.0177 (3/15). refuted.
- H4 paired contrast lexicon: -0.0033 (8/15). refuted.
- H5 style counts: +0.0232 (11/15). Just under the 12/15 bar.
- H6 out-of-fold threshold: +0.0539 (15/15). supported. Largest effect.
- H7 NB-SVM scaling: -0.0771 (0/15). refuted.

## Round 2 (confirmatory combinations vs normalized baseline B1 = 0.3490)
- char(1,4)+style: +0.0329 (13/15). Supported in combination.
- B1 + threshold: +0.0660 (15/15).
- char(1,4)+style+threshold: +0.0787 (15/15), F1 0.4278.
- Earlier proposal (VADER features) on B1: +0.0053 (8/15). Not supported.
- C and class weight (exploratory): differences under 0.01, within noise.

## Notes after round 1
- The decision rule matters several times more than any feature set.
- Tuned thresholds push recall to 0.75-0.84 at 25% sarcasm. The test set has
  14.3% sarcasm (published by the organisers), so a threshold tuned at the
  training ratio should over-predict sarcasm there.
- Literature: I2C and JCT saw validation 0.40-0.60 collapse to 0.18-0.25 on
  test. Nobody has analysed this as distribution shift.
- Next: look closer at the decision rule. New hypothesis H8 below.

## Round 3 (H8 shift-aware threshold) - refuted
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

## Round 4 (ratio-free view, ROC AUC, exploratory metric)
- B1 0.6040; +style +0.0259 (15/15); +char(1,4) +0.0156 (13/15);
  word+char+style 0.6388, +0.0348 (15/15); adding VADER +0.0010 more.
- Rephrase negatives -0.0075 (3/15); pair lexicon +0.0030 (9/15).
- Ranking quality is the limit: AUC 0.64 caps F1 near 0.29 at ratio 0.143.

## Notes after round 2
- Decision rules cannot help at the test ratio. Only better ranking can.
- Lexical features plateau near AUC 0.64. Next: try frozen
  pretrained encoders as feature extractors (no fine-tuning), H9.

## Round 5 (H9, H10; confirmatory; CV ROC AUC, lexical model = 0.6388)
- E1 MiniLM (general sentence encoder): 0.6266, -0.0123 (5/15). No gain.
- E2 Twitter RoBERTa sentiment: 0.7341, +0.0953 (15/15).
- E3 BERTweet (no task labels): 0.7346, +0.0957 (15/15).
- E4 Twitter RoBERTa irony: 0.7348, +0.0959 (15/15).
- H9 supported for the three Twitter-pretrained encoders. They tie, so
  sentiment or irony supervision adds nothing as a frozen feature; pretraining
  on tweets is what matters.
- H10 fusion with the lexical model: +0.002 over the encoder alone. refuted.
- CPU time: about 66 s per base-size encoder for all 4,867 tweets.

## Round 6 (exploratory; regularisation and encoder averaging)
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

## Six additions (protocol addendum 4)

### A1 second data set: SemEval-2018 Task 3 Subtask A, irony (confirmatory)
Train 3,834 (49.8% ironic), test 784 (39.7% ironic). No re-tuning.

| Model | CV AUC | CV F1 | CV F1 at test share | Test AUC | Test F1 | Test F1, tuned threshold |
|---|---:|---:|---:|---:|---:|---:|
| B0 word TF-IDF (raw text) | 0.7096 | 0.6452 | 0.5927 | 0.7087 | 0.5941 | 0.6149 |
| B1 word TF-IDF (normalized) | 0.6849 | 0.6217 | 0.5694 | 0.6653 | 0.5457 | 0.5797 |
| B1 + VADER features | 0.6847 | 0.6181 | 0.5662 | 0.6678 | 0.5501 | 0.5797 |
| LEX word + char + style | 0.7114 | 0.6434 | 0.5938 | 0.7018 | 0.5687 | 0.6131 |
| E1 MiniLM (general) | 0.6998 | 0.6321 | 0.5801 | 0.7229 | 0.6075 | 0.6183 |
| E2 Twitter RoBERTa sentiment | 0.7810 | 0.7072 | 0.6575 | 0.8095 | 0.6580 | 0.6773 |
| E3 BERTweet | 0.7873 | 0.7051 | 0.6580 | 0.8573 | 0.7228 | 0.6977 |
| P proposed (E2 + E3) | 0.8056 | 0.7250 | 0.6783 | 0.8617 | 0.7217 | 0.7148 |

Published (Van Hee et al. 2018, Table 3): top system THU NGN F1 0.705;
organisers' SVM baseline F1 0.589; 43 teams.

Predictions:
1. HELD. E2 and E3 beat LEX: CV AUC +0.0697 and +0.0759 (15/15 each), test F1
   0.6580 and 0.7228 vs 0.5687. E1 vs LEX in CV: -0.0116 (6/15). On the test
   set E1 (0.6075) is above LEX.
2. HELD. P vs E2 +0.0246, P vs E3 +0.0183 CV AUC (15/15 each). On the test set
   P (0.7217) equals E3 alone (0.7228).
3. HELD. VADER vs B1: -0.0002 CV AUC (8/15).
4. HELD. B0: 0.5927 converted, 0.5941 measured. LEX: 0.5938 converted, 0.5687
   measured.
5. FAILED. Threshold tuning changed test F1 by more than 0.01 for 6 of 8
   models: +0.02 to +0.04 for the lexical models, -0.0251 for E3, -0.0069 for P.
   Reading: tuning moves thresholds down (0.29 to 0.42). That pays off when
   positives are common (39.7% here) and not when they are rare (14.3% on
   iSarcasmEval). This matches the round 3 simulation.

Note: E3 and E2 were pretrained on large tweet collections that may contain
the test tweets as unlabeled text.

### A2 results by sarcasm type (exploratory, CV held-out predictions)
| Type | Tweets | LEX recall | P recall |
|---|---:|---:|---:|
| all sarcastic | 867 | 0.3945 | 0.6478 |
| sarcasm | 713 | 0.4063 | 0.6587 |
| irony | 155 | 0.3376 | 0.6000 |
| satire | 25 | 0.1867 | 0.3333 |
| understatement | 10 | 0.1333 | 0.3333 |
| overstatement | 40 | 0.2000 | 0.4417 |
| rhetorical question | 101 | 0.5677 | 0.7195 |

False positive rate: LEX 0.2242, P 0.2563. P gains on every type. Rhetorical
questions are easiest for both. Satire, understatement and overstatement stay
hard, with few examples (10 to 40).

### A3 why encoder ranking drops on the test set (post-hoc, uses test labels)
- P: TPR 0.6478 (CV) to 0.6950 (test); FPR 0.2563 to 0.3383. The drop comes
  from non-sarcastic test tweets that look sarcastic to the model, not from
  missed sarcasm. Mean score of non-sarcastic tweets: 0.3792 to 0.4298.
- Length does not explain it: score-length correlation is 0.01 to 0.03, and
  test AUC inside length quartiles (0.7005) is not higher than overall (0.7195).
- Test tweets differ from training tweets in both classes: a classifier on
  BERTweet embeddings separates them with AUC 0.8611 (sarcastic) and 0.8602
  (non-sarcastic).
- Side finding: tweet length alone ranks test tweets with AUC 0.6908 (longer =
  sarcastic), above every lexical model (0.6322). In training data length is
  uninformative (AUC 0.4919). Mean length: sarcastic 95.3 (train) and 118.8
  (test); non-sarcastic 100.1 and 82.4.
- Best possible threshold on the test set (oracle): P 0.3973 at 0.65, against
  0.3732 at 0.5.

### A4 fine-tuned BERTweet reference (confirmatory recipe)
| Seed | Test F1 | Precision | Recall | Test AUC | Train time |
|---|---:|---:|---:|---:|---:|
| 42 | 0.4306 | 0.3298 | 0.6200 | 0.7338 | 112 s |
| 43 | 0.4491 | 0.3606 | 0.5950 | 0.7337 | 137 s |
| 44 | 0.4522 | 0.3576 | 0.6150 | 0.7470 | 127 s |

Mean test F1 0.4439, mean AUC 0.7382, on the laptop GPU (Apple MPS).
Prediction FAILED on both parts: the gap to P is 0.0707 F1 (predicted under
0.05), and the cost on a laptop GPU is about 2 minutes, not 10 times more.
CPU-only training time was not measured.

### A5 learning curve (exploratory, CV ROC AUC)
| Training tweets | LEX | E3 | P |
|---:|---:|---:|---:|
| 277 | 0.5773 | 0.6506 | 0.6837 |
| 693 | 0.6131 | 0.7006 | 0.7205 |
| 1,386 | 0.6256 | 0.7292 | 0.7456 |
| 2,080 | 0.6343 | 0.7424 | 0.7588 |
| 2,773 | 0.6388 | 0.7481 | 0.7661 |

P beats LEX in 15 of 15 splits at every size. P with 277 tweets (0.6837) is
above LEX with all 2,773 (0.6388).

### A6 Subtask C: pick the sarcastic text of a pair (confirmatory)
| Model | CV pair accuracy | Test accuracy (200 pairs) |
|---|---:|---:|
| LEX | 0.6363 | 0.610 |
| E3 | 0.6863 | 0.735 |
| P | 0.7047 | 0.745 |

Prediction HELD. Models were trained on Subtask A tweets only, never on
pairs. Published (Abu Farha et al. 2022, Table 9): top 0.870, organisers' BERT
baseline 0.765, organisers' SVM baseline 0.495, median of 16 teams 0.7425.

## Notes after round 3
- The frozen method transfers to a second data set and a second subtask
  without re-tuning.
- Fine-tuning BERTweet is clearly better on Subtask A (0.4439 vs 0.3732) and
  fits a laptop GPU. The frozen method's remaining advantages: no GPU, no
  training instability, and strong results with few labels.
- Threshold tuning helps when positives are common and hurts when rare.
- The iSarcasmEval test set differs from its training set in both classes, and
  tweet length alone carries label information only in the test set.

## 2026-11-23 Addendum 5: checks owed to the submitted proposal

Read the group's proposal for the first time. It frames the work as a question
("investigates whether"), so a mixed answer fits it. Ran notebook 07.

- C1 confirmed. Localized VADER beats whole-text VADER in 5 of 15 splits
  (mean -0.0090). Class-weighted test F1: whole-text 0.3199, localized 0.3156.
- C2 confirmed. Localized - whole-text on test: -0.0043 [-0.0252, +0.0160].
  Not predicted: Proposed - TF-IDF is +0.0327 [+0.0086, +0.0572], so the test
  gain is not chance on this test set.
- C3 (exploratory). Single-feature AUC: sentiment range 0.5249 train, 0.7061
  test; whole-text compound 0.5239 train, 0.7128 test. Same pattern as tweet
  length in A3 (0.4919 train, 0.6908 test). The test set rewards sentiment and
  length cues that carry no signal in training data. Hand reading of 40 false
  negatives: 6 visible in words, 11 world knowledge, 15 outside context, 8 other.
- Older environment (Python 3.9, scikit-learn 1.2.2): same conclusions; the
  known boundary tweet moves "+ Linguistic" from 0.2912 to 0.2938.
