# Example health reports (CNN (sensor-failure training))

## Cycle 336

| Check | Diagnosis | Confidence | True condition | Main evidence |
|---|---|---|---|---|
| Cooler condition | Close to total failure | 94% | Close to total failure | FS1, PS6, PS5 |
| Valve condition | Optimal switching | 74% | Optimal switching | FS1, PS3, PS1 |
| Pump internal leakage | No leakage | 90% | No leakage | FS1, PS5, PS6 |
| Hydraulic accumulator | Close to total failure (wrong) | 40% | Slightly reduced pressure | FS1, PS5, PS1 |
| Operating stability | Stable operation (wrong) | 80% | Not yet stable | PS6, PS5, FS1 |

## Cycle 599

| Check | Diagnosis | Confidence | True condition | Main evidence |
|---|---|---|---|---|
| Cooler condition | Close to total failure | 88% | Close to total failure | PS5, VS1, FS1 |
| Valve condition | Optimal switching | 81% | Optimal switching | FS1, VS1, PS1 |
| Pump internal leakage | No leakage | 100% | No leakage | FS1, PS5, PS6 |
| Hydraulic accumulator | Close to total failure | 87% | Close to total failure | PS6, VS1, FS1 |
| Operating stability | Stable operation (wrong) | 77% | Not yet stable | FS1, PS6, PS5 |

## Cycle 716

| Check | Diagnosis | Confidence | True condition | Main evidence |
|---|---|---|---|---|
| Cooler condition | Close to total failure | 93% | Close to total failure | PS5, FS1, PS6 |
| Valve condition | Small lag | 88% | Small lag | FS1, PS6, PS5 |
| Pump internal leakage | No leakage | 82% | No leakage | FS1, PS5, PS6 |
| Hydraulic accumulator | Close to total failure | 38% | Close to total failure | FS1, PS6, PS5 |
| Operating stability | Stable operation | 96% | Stable operation | FS1, PS5, PS6 |

## Cycle 1964

| Check | Diagnosis | Confidence | True condition | Main evidence |
|---|---|---|---|---|
| Cooler condition | Full efficiency | 95% | Full efficiency | FS1, PS1, PS6 |
| Valve condition | Small lag | 93% | Small lag | FS1, PS1, PS3 |
| Pump internal leakage | Severe leakage | 94% | Severe leakage | FS1, PS1, PS3 |
| Hydraulic accumulator | Slightly reduced pressure (wrong) | 86% | Severely reduced pressure | FS1, PS3, PS1 |
| Operating stability | Stable operation | 96% | Stable operation | FS1, PS1, PS5 |
