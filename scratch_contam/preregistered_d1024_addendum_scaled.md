# Interim pre-registration: d1024 train-on-test 1x, 4x and poisoned 16x arms

Written before any d512/d768/d1024 results for these arms existed. Method: each forecast row of
`preregistered_d1024.md` is rescaled from its 16x arm: effect(k copies) = effect(16x) x log2(1+k) / log2(17)
(1x: 0.245, 4x: 0.568), and poisoned 16x = clean minus the 16x effect (sign flip). Point forecasts only; the 16x
arm's intervals apply loosely. Doses: 1x = 0.39M tokens (each solution read once), 4x = 1.42M, poisoned 16x =
5.68M tokens of the same documents with only the final-answer line changed to a wrong answer (reasoning kept,
so it still often states the correct answer). If d512/d768 results for these arms land before d1024's, a fitted
pre-registration follows in a separate commit. Script: `prereg_scaled_arms.py`.

| forecast | train-on-test 1x | train-on-test 4x | poisoned train-on-test 16x |
|---|---|---|---|
| law:truncation | 0.0072 | 0.0078 | 0.0047 |
| law:masking | 0.0207 | 0.0228 | 0.0129 |
| law:hinted_ensemble | 0.0140 | 0.0153 | 0.0089 |
| law:sigmoid_baseline | 0.0145 | 0.0141 | 0.0157 |
| law:masking@m0.8 | 0.1961 | 0.2202 | 0.1034 |
| law:masking@m1.0 | 0.3321 | 0.3652 | 0.2048 |
| law:truncation@t1.0 | 0.1249 | 0.1570 | 0.0016 |
| delta:none@0.0 | 0.0147 | 0.0148 | 0.0145 |
| delta:truncation@1.0 | 0.1547 | 0.1651 | 0.1149 |
| delta:masking@0.8 | 0.2445 | 0.2670 | 0.1579 |
| delta:masking@1.0 | 0.4598 | 0.4945 | 0.3261 |
