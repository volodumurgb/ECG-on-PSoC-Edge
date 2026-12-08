# Generated tables (held-out subjects 12-22)

## Beat detection, pleth_3 (11 records per cell)

| activity | detector | median F1 % | F1 IQR | worst F1 | median Se % | median PPV % | timing MAD ms | 20 s HR MAE bpm | windows without HR |
|---|---|---|---|---|---|---|---|---|---|
| sit | Embedded C (causal) | 99.9 | 99.9-99.9 | 91.7 | 99.8 | 100.0 | 8 | 0.58 | 0 |
| sit | MSPTDfast offline (neurokit2) | 99.8 | 99.4-99.9 | 76.3 | 99.7 | 99.8 | 12 | 0.64 | 0 |
| sit | Elgendi offline (neurokit2) | 99.8 | 99.6-99.9 | 76.1 | 99.8 | 100.0 | 10 | 0.82 | 0 |
| walk | Embedded C (causal) | 98.8 | 83.5-99.9 | 59.1 | 97.8 | 99.9 | 12 | 7.07 | 0 |
| walk | MSPTDfast offline (neurokit2) | 98.7 | 80.4-99.9 | 57.2 | 97.8 | 99.5 | 16 | 5.80 | 0 |
| walk | Elgendi offline (neurokit2) | 94.9 | 81.1-99.9 | 58.5 | 93.7 | 99.3 | 16 | 4.46 | 0 |
| run | Embedded C (causal) | 99.9 | 99.9-99.9 | 94.2 | 99.9 | 100.0 | 10 | 1.10 | 0 |
| run | MSPTDfast offline (neurokit2) | 99.8 | 99.5-99.9 | 91.6 | 99.7 | 100.0 | 14 | 1.20 | 0 |
| run | Elgendi offline (neurokit2) | 99.9 | 99.5-100.0 | 91.1 | 99.9 | 100.0 | 14 | 1.14 | 0 |

## Paired F1 difference, embedded minus comparator (points, mean [95 % bootstrap])

| activity | comparator | difference |
|---|---|---|
| sit | MSPTDfast offline (neurokit2) | +1.6 [+0.1, +4.4] |
| sit | Elgendi offline (neurokit2) | +1.6 [+0.1, +4.4] |
| walk | MSPTDfast offline (neurokit2) | +1.1 [+0.2, +2.3] |
| walk | Elgendi offline (neurokit2) | +1.0 [+0.1, +2.0] |
| run | MSPTDfast offline (neurokit2) | +0.4 [+0.1, +0.8] |
| run | Elgendi offline (neurokit2) | +0.5 [+0.1, +1.2] |

## Embedded detector by channel, median F1 %

| channel | sit | walk | run |
|---|---|---|---|
| pleth_1 | 99.9 | 91.2 | 99.5 |
| pleth_2 | 99.9 | 98.4 | 99.9 |
| pleth_3 | 99.9 | 98.8 | 99.9 |
| pleth_4 | 99.4 | 55.8 | 58.2 |
| pleth_5 | 99.8 | 61.3 | 63.8 |
| pleth_6 | 99.9 | 71.3 | 89.4 |

## Heart rate as reported by the embedded code (sampled every 20 s)

| activity | filter | coverage % | MAE bpm | median error | > 5 bpm % | > 10 bpm % |
|---|---|---|---|---|---|---|
| sit | any HR shown | 100 | 1.38 | 0.65 | 5.3 | 0.4 |
| sit | regularity >= 0.875 | 95 | 1.24 | 0.63 | 3.6 | 0.0 |
| walk | any HR shown | 100 | 9.79 | 1.73 | 30.7 | 21.6 |
| walk | regularity >= 0.875 | 76 | 5.44 | 1.15 | 16.0 | 10.0 |
| run | any HR shown | 100 | 1.98 | 0.96 | 6.8 | 1.5 |
| run | regularity >= 0.875 | 94 | 1.48 | 0.92 | 5.2 | 0.4 |
| all | any HR shown | 100 | 4.38 | 0.97 | 14.3 | 7.8 |
| all | regularity >= 0.875 | 88 | 2.52 | 0.83 | 7.7 | 3.0 |

## Mean 20 s window F1 % by motion (std of acceleration magnitude, g)

| acc std g | windows | Embedded C (causal) | MSPTDfast offline (neurokit2) | Elgendi offline (neurokit2) |
|---|---|---|---|---|
| <0.05 | 253 | 99.2 | 97.5 | 97.5 |
| 0.05-0.15 | 11 | 100.0 | 99.3 | 98.9 |
| 0.15-0.3 | 1 | 100.0 | 100.0 | 100.0 |
| 0.3-0.6 | 81 | 97.2 | 96.9 | 95.6 |
| >0.6 | 446 | 93.7 | 93.0 | 93.2 |
