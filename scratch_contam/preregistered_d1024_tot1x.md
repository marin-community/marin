# Pre-registered forecasts: Mix25 d1024 SFT under contamination (hinted OlympiadBench)

Fit on d512, d768 (clean SFT and five contamination arms each); target d1024, whose contaminated
runs had not been evaluated when this file was written. Capability = log10 logged cumulative training FLOPs:
d512 2.220e+19, d768 1.491e+20, d1024 7.713e+20.
Point forecast on all 655 problems, with a 90% bootstrap interval over problems (40 resamples).
Delta transfer uses d1024's measured clean-SFT cells as the base; `delta-effect` rows give the forecast
arm-minus-clean effect when the target's clean SFT was not yet measured.

Key: `law:<kind>` = H=0 forecast of the hinted joint laws / ensemble / sigmoid baseline;
`law:masking@m0.8` etc. = the joint law's prediction of that hinted cell; `delta:<method>@<H>` = delta transfer.

| forecast | train-on-test 1x |
|---|---|
| law:truncation | 0.0071 [0.0060, 0.0086] |
| law:masking | 0.0169 [0.0153, 0.0191] |
| law:hinted_ensemble | 0.0120 [0.0107, 0.0135] |
| law:sigmoid_baseline | 0.0087 [0.0068, 0.0119] |
| law:masking@m0.8 | 0.1527 [0.1403, 0.1708] |
| law:masking@m1.0 | 0.2620 [0.2369, 0.2938] |
| law:truncation@t1.0 | 0.0982 [0.0745, 0.1218] |
| delta:none@0.0 | 0.0106 [0.0074, 0.0152] |
| delta:truncation@1.0 | 0.1435 [0.1224, 0.1651] |
| delta:masking@0.8 | 0.2088 [0.1908, 0.2346] |
| delta:masking@1.0 | 0.4096 [0.3768, 0.4356] |
