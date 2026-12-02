# Pre-registered forecasts: Mix25 d1536 SFT under contamination (hinted OlympiadBench)

Fit on d512, d768, d1024 (clean SFT and five contamination arms each); target d1536, whose contaminated
runs had not been evaluated when this file was written. Capability = log10 logged cumulative training FLOPs:
d512 2.220e+19, d768 1.491e+20, d1024 7.713e+20, d1536 5.219e+21.
Point forecast on all 655 problems, with a 90% bootstrap interval over problems (40 resamples).
Delta transfer uses d1536's measured clean-SFT cells as the base; `delta-effect` rows give the forecast
arm-minus-clean effect when the target's clean SFT was not yet measured.

Key: `law:<kind>` = H=0 forecast of the hinted joint laws / ensemble / sigmoid baseline;
`law:masking@m0.8` etc. = the joint law's prediction of that hinted cell; `delta:<method>@<H>` = delta transfer.

| forecast | clean SFT | numbers 25% | numbers 75% | numbers 100% | train-on-test 16x |
|---|---|---|---|---|---|
| law:truncation | 0.0091 [0.0081, 0.0108] | 0.0086 [0.0077, 0.0103] | 0.0074 [0.0063, 0.0085] | 0.0071 [0.0059, 0.0083] | 0.0120 [0.0104, 0.0143] |
| law:masking | 0.0292 [0.0275, 0.0317] | 0.0264 [0.0245, 0.0290] | 0.0211 [0.0193, 0.0240] | 0.0226 [0.0202, 0.0256] | 0.0404 [0.0383, 0.0436] |
| law:hinted_ensemble | 0.0192 [0.0182, 0.0210] | 0.0175 [0.0167, 0.0191] | 0.0143 [0.0132, 0.0159] | 0.0148 [0.0133, 0.0163] | 0.0262 [0.0248, 0.0284] |
| law:sigmoid_baseline | 0.0243 [0.0203, 0.0347] | 0.0244 [0.0183, 0.0329] | 0.0138 [0.0101, 0.0171] | 0.0116 [0.0095, 0.0142] | 0.0239 [0.0177, 0.0343] |
| law:masking@m0.8 | 0.3749 [0.3565, 0.4009] | 0.3885 [0.3712, 0.4136] | 0.3464 [0.3224, 0.3770] | 0.3892 [0.3505, 0.4259] | 0.5302 [0.5052, 0.5521] |
| law:masking@m1.0 | 0.6051 [0.5790, 0.6322] | 0.6221 [0.5946, 0.6487] | 0.5730 [0.5265, 0.6164] | 0.6079 [0.5233, 0.6428] | 0.7617 [0.7331, 0.7783] |
| law:truncation@t1.0 | 0.2436 [0.2006, 0.3550] | 0.2517 [0.1850, 0.3454] | 0.3216 [0.1769, 0.3907] | 0.4256 [0.2577, 0.6132] | 0.6006 [0.5577, 0.6490] |
| delta-effect:none@0.0 | 0.0000 [0.0000, 0.0000] | 0.0018 [-0.0035, 0.0064] | -0.0068 [-0.0131, -0.0018] | -0.0106 [-0.0171, -0.0059] | 0.0020 [-0.0043, 0.0061] |
| delta-effect:truncation@1.0 | 0.0000 [0.0000, 0.0000] | -0.0210 [-0.0357, -0.0052] | -0.0883 [-0.1198, -0.0698] | -0.0985 [-0.1346, -0.0700] | 0.2145 [0.1769, 0.2401] |
| delta-effect:masking@0.8 | 0.0000 [0.0000, 0.0000] | 0.0099 [-0.0114, 0.0319] | -0.0673 [-0.0886, -0.0492] | -0.0604 [-0.0870, -0.0360] | 0.1486 [0.1219, 0.1771] |
| delta-effect:masking@1.0 | 0.0000 [0.0000, 0.0000] | -0.0125 [-0.0345, 0.0103] | -0.1347 [-0.1555, -0.1057] | -0.1364 [-0.1657, -0.1127] | 0.2736 [0.2270, 0.3060] |

## Notes recorded before results

- Written before any d1536 contamination or clean SFT existed (d1536's 65K LCE phase had not started). Delta
  transfer therefore gives `delta-effect` rows: the forecast arm-minus-clean effect, to add to the measured clean
  d1536 SFT once it exists.
- d1536 capability is estimated: base pretraining 1.83131e21 FLOPs x 2.85 (logged SFT/base ratios: d512 2.22,
  d768 2.72, d1024 2.82). The laws use log10(5.22e21) = 21.72.
- Arms here: clean, numbers 25/75/100%, train-on-test 16x. Numbers 50%, train-on-test 1x/4x and poisoned 16x
  follow in an addendum once their d1024 results exist (d1024 numbers 50% was relaunched after landing on a bad node).
- Leak dose fixed at 16 copies (5.67M tokens) = 0.063% of d1536's 9.03B SFT tokens (d1024 0.19%).
- d1536 SFTs run on 4 nodes with context axis 4, like d1024.
