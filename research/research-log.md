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
