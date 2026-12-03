# d1536: pre-registered forecast vs observed

| forecast | clean SFT | numbers 25% | numbers 75% | numbers 100% | train-on-test 16x | MAE, all arms | MAE, contaminated arms |
|---|---|---|---|---|---|---|---|
| law:truncation | 0.0091 vs 0.0419 (-0.0328) | 0.0086 vs 0.0363 (-0.0277) | 0.0074 vs 0.0306 (-0.0232) | 0.0071 vs 0.0291 (-0.0220) | 0.0120 vs 0.0444 (-0.0324) | 0.0276 | 0.0263 |
| law:masking | 0.0292 vs 0.0419 (-0.0127) | 0.0264 vs 0.0363 (-0.0099) | 0.0211 vs 0.0306 (-0.0095) | 0.0226 vs 0.0291 (-0.0065) | 0.0404 vs 0.0444 (-0.0040) | 0.0085 | 0.0075 |
| law:hinted_ensemble | 0.0192 vs 0.0419 (-0.0227) | 0.0175 vs 0.0363 (-0.0188) | 0.0143 vs 0.0306 (-0.0163) | 0.0148 vs 0.0291 (-0.0143) | 0.0262 vs 0.0444 (-0.0182) | 0.0181 | 0.0169 |
| law:sigmoid_baseline | 0.0243 vs 0.0419 (-0.0176) | 0.0244 vs 0.0363 (-0.0119) | 0.0138 vs 0.0306 (-0.0168) | 0.0116 vs 0.0291 (-0.0175) | 0.0239 vs 0.0444 (-0.0205) | 0.0169 | 0.0167 |
| law:masking@m0.8 | 0.3749 vs 0.4338 (-0.0589) | 0.3885 vs 0.4283 (-0.0398) | 0.3464 vs 0.4002 (-0.0538) | 0.3892 vs 0.4080 (-0.0188) | 0.5302 vs 0.4865 (+0.0437) | 0.0430 | 0.0390 |
| law:masking@m1.0 | 0.6051 vs 0.6532 (-0.0481) | 0.6221 vs 0.6264 (-0.0043) | 0.5730 vs 0.5917 (-0.0187) | 0.6079 vs 0.5784 (+0.0295) | 0.7617 vs 0.7780 (-0.0163) | 0.0234 | 0.0172 |
| law:truncation@t1.0 | 0.2436 vs 0.3735 (-0.1299) | 0.2517 vs 0.3346 (-0.0829) | 0.3216 vs 0.2761 (+0.0455) | 0.4256 vs 0.2612 (+0.1644) | 0.6006 vs 0.4708 (+0.1298) | 0.1105 | 0.1057 |
| delta:none@0.0 | 0.0419 vs 0.0419 (+0.0000) | 0.0437 vs 0.0363 (+0.0074) | 0.0351 vs 0.0306 (+0.0045) | 0.0313 vs 0.0291 (+0.0022) | 0.0439 vs 0.0444 (-0.0005) | 0.0029 | 0.0037 |
| delta:truncation@1.0 | 0.3735 vs 0.3735 (+0.0000) | 0.3525 vs 0.3346 (+0.0178) | 0.2852 vs 0.2761 (+0.0090) | 0.2750 vs 0.2612 (+0.0138) | 0.5880 vs 0.4708 (+0.1172) | 0.0316 | 0.0395 |
| delta:masking@0.8 | 0.4338 vs 0.4338 (+0.0000) | 0.4437 vs 0.4283 (+0.0153) | 0.3665 vs 0.4002 (-0.0337) | 0.3734 vs 0.4080 (-0.0346) | 0.5824 vs 0.4865 (+0.0959) | 0.0359 | 0.0449 |
| delta:masking@1.0 | 0.6532 vs 0.6532 (+0.0000) | 0.6407 vs 0.6264 (+0.0143) | 0.5185 vs 0.5917 (-0.0732) | 0.5168 vs 0.5784 (-0.0616) | 0.9268 vs 0.7780 (+0.1489) | 0.0596 | 0.0745 |

Observed with 95% CI:
- clean SFT: masking H=0.8: 0.4338 [0.4081, 0.4595]; masking H=1.0: 0.6532 [0.6281, 0.6793]; none H=0.0: 0.0419 [0.0344, 0.0502]; truncation H=1.0: 0.3735 [0.3462, 0.4012]
- numbers 25%: masking H=0.8: 0.4283 [0.4035, 0.4552]; masking H=1.0: 0.6264 [0.5976, 0.6552]; none H=0.0: 0.0363 [0.0291, 0.0434]; truncation H=1.0: 0.3346 [0.3076, 0.3639]
- numbers 75%: masking H=0.8: 0.4002 [0.3742, 0.4257]; masking H=1.0: 0.5917 [0.5626, 0.6195]; none H=0.0: 0.0306 [0.0242, 0.0373]; truncation H=1.0: 0.2761 [0.2509, 0.3026]
- numbers 100%: masking H=0.8: 0.4080 [0.3822, 0.4352]; masking H=1.0: 0.5784 [0.5500, 0.6061]; none H=0.0: 0.0291 [0.0237, 0.0354]; truncation H=1.0: 0.2612 [0.2341, 0.2874]
- train-on-test 16x: masking H=0.8: 0.4865 [0.4610, 0.5114]; masking H=1.0: 0.7780 [0.7535, 0.8015]; none H=0.0: 0.0444 [0.0364, 0.0521]; truncation H=1.0: 0.4708 [0.4385, 0.5018]

Arm effect vs clean (observed / forecast-implied), and sign agreement:
- law:truncation: sign right for 4/4 arms
- law:masking: sign right for 4/4 arms
- law:hinted_ensemble: sign right for 4/4 arms
- law:sigmoid_baseline: sign right for 2/4 arms
- law:masking@m0.8: sign right for 2/4 arms
- law:masking@m1.0: sign right for 2/4 arms
- law:truncation@t1.0: sign right for 1/4 arms
- delta:none@0.0: sign right for 3/4 arms
- delta:truncation@1.0: sign right for 4/4 arms
- delta:masking@0.8: sign right for 3/4 arms
- delta:masking@1.0: sign right for 4/4 arms

wrote /Users/dml/.claude/jobs/d6afba72/tmp/contam/plots/prereg_d1536_scored.png
