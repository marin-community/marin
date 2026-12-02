# Pre-registered forecasts: Mix25 d1024 SFT under contamination (hinted OlympiadBench)

Fit on d512, d768 (clean SFT and five contamination arms each); target d1024, whose contaminated
runs had not been evaluated when this file was written. Capability = log10 logged cumulative training FLOPs:
d512 2.220e+19, d768 1.491e+20, d1024 7.713e+20.
Point forecast on all 655 problems, with a 90% bootstrap interval over problems (40 resamples).
Delta transfer uses d1024's measured clean-SFT cells as the base.

Key: `law:<kind>` = H=0 forecast of the hinted joint laws / ensemble / sigmoid baseline;
`law:masking@m0.8` etc. = the joint law's prediction of that hinted cell; `delta:<method>@<H>` = delta transfer.

| forecast | clean SFT | numbers 25% | numbers 50% | numbers 75% | numbers 100% | train-on-test 16x |
|---|---|---|---|---|---|---|
| law:truncation | 0.0067 [0.0058, 0.0080] | 0.0062 [0.0054, 0.0073] | 0.0060 [0.0052, 0.0070] | 0.0059 [0.0048, 0.0067] | 0.0058 [0.0049, 0.0067] | 0.0087 [0.0073, 0.0105] |
| law:masking | 0.0192 [0.0180, 0.0209] | 0.0167 [0.0157, 0.0184] | 0.0150 [0.0138, 0.0165] | 0.0114 [0.0105, 0.0134] | 0.0100 [0.0090, 0.0118] | 0.0255 [0.0240, 0.0278] |
| law:hinted_ensemble | 0.0130 [0.0119, 0.0141] | 0.0115 [0.0107, 0.0124] | 0.0105 [0.0098, 0.0117] | 0.0086 [0.0080, 0.0097] | 0.0079 [0.0073, 0.0091] | 0.0171 [0.0157, 0.0191] |
| law:sigmoid_baseline | 0.0147 [0.0114, 0.0188] | 0.0092 [0.0071, 0.0128] | 0.0086 [0.0059, 0.0125] | 0.0078 [0.0057, 0.0099] | 0.0097 [0.0069, 0.0126] | 0.0137 [0.0095, 0.0203] |
| law:masking@m0.8 | 0.1779 [0.1600, 0.1929] | 0.1785 [0.1601, 0.1924] | 0.1643 [0.1479, 0.1833] | 0.1178 [0.1056, 0.1369] | 0.0865 [0.0746, 0.0978] | 0.2524 [0.2379, 0.2701] |
| law:masking@m1.0 | 0.3071 [0.2795, 0.3333] | 0.3124 [0.2832, 0.3381] | 0.3031 [0.2698, 0.3372] | 0.2165 [0.1869, 0.2411] | 0.1613 [0.1386, 0.1821] | 0.4094 [0.3846, 0.4391] |
| law:truncation@t1.0 | 0.1007 [0.0803, 0.1282] | 0.0810 [0.0601, 0.1140] | 0.0775 [0.0506, 0.1247] | 0.0495 [0.0258, 0.0652] | 0.0261 [0.0149, 0.0463] | 0.1998 [0.1242, 0.2464] |
| delta:none@0.0 | 0.0147 [0.0127, 0.0180] | 0.0108 [0.0080, 0.0150] | 0.0103 [0.0084, 0.0134] | 0.0096 [0.0064, 0.0136] | 0.0108 [0.0076, 0.0146] | 0.0149 [0.0108, 0.0203] |
| delta:truncation@1.0 | 0.1469 [0.1332, 0.1668] | 0.1367 [0.1220, 0.1570] | 0.1130 [0.0968, 0.1400] | 0.0727 [0.0584, 0.0915] | 0.0590 [0.0457, 0.0781] | 0.1789 [0.1550, 0.2089] |
| delta:masking@0.8 | 0.2275 [0.2137, 0.2429] | 0.2211 [0.2061, 0.2415] | 0.1979 [0.1748, 0.2157] | 0.1701 [0.1534, 0.1885] | 0.1329 [0.1166, 0.1523] | 0.2971 [0.2795, 0.3266] |
| delta:masking@1.0 | 0.4335 [0.4130, 0.4528] | 0.4247 [0.3954, 0.4443] | 0.4035 [0.3727, 0.4318] | 0.3093 [0.2805, 0.3357] | 0.2558 [0.2204, 0.2779] | 0.5409 [0.5089, 0.5715] |

## Notes recorded before results

- Leak dose is fixed at 16 copies of all 655 solutions (5.67M tokens). As a share of each rung's SFT tokens that is
  1.45% at d512 (0.39B), 0.50% at d768 (1.14B) and 0.19% at d1024 (3.04B); the forecasts do not adjust for this.
- d1024's SFTs run on 4 nodes with context axis 4 (the only d1024 SFT layout that trains); d512/d768 ran on 1 node.
  The clean d1024 SFT on this layout dropped about 25.8% of expert assignments vs 16-17% for the 1-node d512/d768 SFTs.
- Two source rungs only: every law and the delta transfer extrapolate from two points.
- Controls are between-model: each arm is a separate SFT run, compared with the clean SFT of the same rung.
