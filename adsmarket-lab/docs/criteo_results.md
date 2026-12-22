# Real randomized ad data: results

**Real data, separate from the simulator.** 13,979,592 users from Criteo's public uplift dataset. The plan was
[committed first](criteo_protocol.md). Numbers come from [`outputs/criteo/`](../outputs/criteo/), and a second full
run gave the same planned results to the last digit.

## In short

- Being eligible for ads raised site visits by **0.7 to 1.0 percentage points**, from 3.8%. The effect is clearly above
  zero. Its size depends on the method, and the two methods disagree by more than chance allows.
- The planned balance check passed, but its limit was too loose to catch that disagreement. **The assignment does not
  behave like one fair coin-flip for everyone.** Pooling tests that treated different shares of users would explain it.
  The file has no test identifier, so this can't be confirmed.
- Comparing people who saw ads with people who didn't suggests a 37.9-point effect. The randomized estimate per
  exposed user is 28.7 points.
- An uplift model was **not** better than simply ranking users by their predicted visit rate.

## 1. Is the randomization intact?

The planned rule passed, narrowly: the largest standardized difference is 0.049 (limit 0.05), and a classifier
predicts treatment with AUC 0.510 (limit 0.52).

*Added after seeing the results:* in standard errors, the same difference is 67. With one fair assignment share it
should be about 3 or less. The modelled share of treated users runs from 84.4% to 89.7% (1st to 99th percentile).

## 2. Effect of being eligible for ads

Percentage points, 95% interval.

| Estimate | Visit | Conversion |
|---|---|---|
| Rate without ads | 3.82 | 0.194 |
| Simple difference (planned headline) | +1.03 (1.01 to 1.06) | +0.115 (0.108 to 0.122) |
| AIPW, boosted trees, constant share | +0.74 (0.72 to 0.76) | +0.098 (0.091 to 0.105) |
| AIPW, logistic outcome model, constant share | +0.71 (0.69 to 0.74) | +0.097 (0.090 to 0.103) |
| AIPW, modelled share *(added later)* | +0.74 (0.72 to 0.77) | +0.097 (0.089 to 0.104) |

The simple estimate stays between 0.97 and 1.14 for visits in ten random tenths of the data. That shows it is stable,
not that it is unbiased: every tenth has the same imbalance. I trust the adjusted estimate more, because three
versions of it agree and it accounts for the imbalance above.

## 3. People who saw ads against people who didn't

Only 3.6% of eligible users saw an ad, and nobody in the control group did.

| Effect on the people who saw an ad | Visit | Conversion |
|---|---|---|
| Naive comparison | +37.9 | +5.25 |
| Randomized (effect ÷ share exposed) | +28.7 (27.9 to 29.5) | +3.20 (3.01 to 3.38) |

The naive comparison is too high because ads reach people who were already more likely to visit. The randomized row
uses the simple difference and assumes that eligibility does nothing unless an ad is seen. With the adjusted effect
from section 2 it would be about 21 points for visits, so the naive error would be larger.

## 4. Can the methods undo a bias we planted?

Error in points of visit rate, averaged over 10 samples of 400,000 users. *Recovers* means the interval contains zero.

| Method | Planned: against +1.03, all features | 6 of 12 hidden | Added later: against +0.77, all features | 6 of 12 hidden |
|---|---|---|---|---|
| Naive | +2.64 | +2.64 | +2.91 | +2.91 |
| OLS | −0.01, recovers | +0.24 | +0.26 | +0.51 |
| IPW | −0.20 | −0.25 | +0.07, recovers | +0.02, recovers |
| AIPW | −0.35 | −0.32 | −0.08, recovers | −0.06, recovers |

![Planned grading of the four methods](../outputs/criteo/planted_bias.png)

Every method removes most of the planted bias. **Which one wins depends on which benchmark is right**, so this
section doesn't rank them. By the planned rule only OLS recovers the effect, and probably for the wrong reason. The
benchmark carries the imbalance from section 1, which the other methods remove along with the planted bias. The
later grading was chosen after seeing the first and uses a benchmark from the same family as AIPW, so it favours AIPW.
Hiding half the features changed little for IPW and AIPW, probably because the visible six overlap with the rest.

## 5. Who should see ads?

Models trained on one half of the users, scored on the other. Qini is extra visits per 1,000 users above random order.

| | Visit | Conversion |
|---|---|---|
| Uplift model (T-learner) | 4.41 | 0.337 |
| Ranking by predicted rate | 4.31 | 0.431 |
| Gain from the uplift model | +0.10 (−0.09 to +0.32) | −0.094 (−0.144 to −0.041) |

![Targeting curves](../outputs/criteo/targeting.png)

By the planned rule the simple ranking stays: the gain for visits could be zero, and for conversions the uplift model is
worse. It does better among the very first users. Its top 10% hold 85% of the extra visits, against 72% for the
simple ranking. That comparison was not a planned test. Scoring with the modelled share gives the same decision for both
outcomes.

## Limits

- Criteo resampled the data so the original lift can't be recovered. These are not campaign results or benchmarks, and say
  nothing about return on spend.
- The pooled-tests explanation is a guess that fits the numbers. It is not tested.
- Features are anonymous, so there is no business reading of who responds.
- One uplift model was tried. Others may do better.

## Reproduce

```bash
python run_criteo.py PATH/criteo-research-uplift-v2.1.csv.gz     # about 15 min
```

## Credit

Diemert, Betlei, Renaudin and Amini, *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018. Data: Criteo AI Lab,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The data is not in this repository. The result
files in `outputs/criteo/` are derived from it and shared under the same license.
