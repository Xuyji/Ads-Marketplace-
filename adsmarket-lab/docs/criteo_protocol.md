# Protocol: real randomized ad data (Criteo)

*Committed before any outcome in the file was read. What was known beforehand: the row count, the share
treated (85%), the feature summaries, and the average visit (4.7%) and conversion (0.29%) rates on the
dataset's public page. The dataset is widely studied, so this is a fixed plan, not a blind one. Changes
after this commit are listed at the end.*

## Data

[Criteo Uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift): 13,979,592 users pooled from several
randomized ad tests. License CC BY-NC-SA 4.0 (non-commercial, with credit). The file is not in this repository.
SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`.

- **Treatment:** the user could be shown ads (`treatment`), assigned at random. **Not** the same as seeing one
  (`exposure`), which happens after assignment and is never used as a control variable.
- **Outcomes:** `visit` (primary) and `conversion` (secondary).
- **Features:** `f0`–`f11`, anonymous and measured before treatment.

## Questions and rules

1. **Is the randomization intact?** Standardized mean differences for 12 features, and the held-out AUC of a
   classifier predicting treatment. If any difference exceeds 0.05 or the AUC exceeds 0.52, the headline is the
   covariate-adjusted estimate and the simple difference is reported as suspect.
2. **What did being eligible for ads do?** Difference in means on all users, 95% interval, Holm correction over
   the two outcomes. Beside it: AIPW with the known assignment share, two-fold cross-fitting.
3. **How wrong is comparing people who saw ads with people who didn't?** That naive estimate against the
   randomized one. Also the effect per exposed user (effect ÷ exposure rate), which assumes that eligibility does
   nothing without exposure.
4. **Which methods undo a known bias?** In 10 separate samples of 400,000 users, control users are dropped with
   a probability that rises with their predicted visit rate. The prediction model is trained on users outside the
   samples. Naive, OLS, IPW and AIPW (the same code as the simulator study) are compared with the full randomized
   estimate. Run twice: with all 12 features visible to the methods, and with the odd-numbered six hidden.
   A method *recovers* the effect if the 95% t-interval of its mean error over the 10 samples contains zero.
5. **Can we target the users an ad would move?** Train on a random half, score on the other. A T-learner uplift
   model against two simpler rules: random order, and ranking by predicted visit rate without ads. The metric is
   the area under the uplift curve minus random (Qini, visits gained per user), with a 200-draw bootstrap.
   The uplift model is preferred only if the 95% interval of its gain over the simple ranking is above zero.

Robustness for question 2: the estimate in 10 random tenths of the data, and AIPW with a logistic outcome
model in place of boosted trees.

Seed 20261222 everywhere. Null and negative results are published as they come.

## What this can't show

- Criteo resampled the data so that the original ad lift can't be recovered. No return-on-spend or industry
  benchmark can be read from it.
- Several tests are pooled with no test identifier, so differences between tests can't be examined.
- Features are anonymous, so "who responds" can't be explained in business terms.
- Results here are never combined with the simulator's. They are a different population and a different question.

## Changes after the first commit

*Added after the first full run.* The balance rule in question 1 passed, narrowly (largest difference 0.049,
limit 0.05). But the simple and the adjusted estimate disagreed by far more than their error allows, which a
single fair coin-flip can't produce. The limit was too loose for 14 million users. So step 6 was added:

- the imbalance in standard errors;
- AIPW with each user's assignment share modelled from the features instead of taken as constant;
- question 4 graded again against that estimate, and question 5 scored again with it.

These are exploratory. The planned results stay as they were, and both are reported.
