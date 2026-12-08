# Hydraulic System Health Monitoring

A multi-task 1D CNN that checks five conditions of an industrial hydraulic test rig (cooler, valve, pump leakage, accumulator and operating stability) from one 60-second cycle of raw sensor data. In condition monitoring a sensor can fail or get noisy, so I trained the network with simulated sensor failures and compared it with classical models when sensors are missing or noisy. The final model is also converted to a small TensorFlow Lite file for edge devices.

![Model comparison](outputs/fig1_model_comparison.png)

## Data

UCI dataset 447, *Condition Monitoring of Hydraulic Systems* (Helwig, Pignanelli & Schütze, 2015, CC BY 4.0, [doi:10.24432/C5CW21](https://doi.org/10.24432/C5CW21)): 2,205 cycles of 60 s from 14 physical sensors (6 pressure, motor power, 2 flow, 4 temperature, vibration) at 1-100 Hz. `run.py` downloads it and checks the archive's SHA-256. The virtual channels (cooling efficiency etc.) are left out because they almost give away the labels.

All sensors are resampled to 10 Hz (600 steps per cycle). Cycles with the same component settings form a block, and whole blocks go to train / validation / test (1337 / 457 / 411 cycles), so the test set has no near-duplicate cycles from training.

## Method

- **Baselines:** random forest and gradient boosting on 12 summary features per channel
- **CNN:** residual 1D CNN with one output head per check, class-weighted loss with label smoothing, checkpoint chosen on validation macro-F1; design picked on the validation set, 3 seeds
- **Sensor-failure training:** a training-only layer randomly switches off whole sensors and adds small noise and gain errors
- **Tests:** clean test set, every single sensor removed, three sensors removed, added noise
- **Explanations:** Grad-CAM over time and gradient × input per sensor
- **Edge:** TensorFlow Lite float32, int8 weights and full int8

## Results (test set, macro-F1)

| Check | Gradient boosting | CNN (normal) | CNN (sensor-failure training) |
|---|---:|---:|---:|
| Cooler | 1.000 | 1.000 | 1.000 |
| Valve | 0.991 | 0.997 | 0.999 |
| Pump leakage | 0.973 | 0.987 | 0.896 |
| Accumulator | 0.856 | 0.653 | 0.604 |
| Stability | 0.710 | 0.694 | 0.728 |

- With the PS2 pressure sensor failed, valve diagnosis stays at **0.997** for the sensor-failure CNN, while random forest and gradient boosting fall to 0.07 and 0.05
- With added noise the sensor-failure CNN averages **0.80** macro-F1 over the five checks, gradient boosting 0.36
- The accumulator is the weak check for the CNNs (about 0.60-0.65 against 0.85 for the classical models), and sensor-failure training costs some pump accuracy on clean data
- TensorFlow Lite with int8 weights: **362 KB** (11× smaller than the 4 MB Keras model), about 1.5 ms per cycle on CPU, mean macro-F1 0.847 vs 0.848

![One sensor failed](outputs/fig2_one_sensor_failure.png)

Example report from the model for one test cycle is in [`outputs/health_report_examples.md`](outputs/health_report_examples.md).

## Run it

Needs TensorFlow; a GPU (Colab or Kaggle) is recommended.

```bash
pip install -r requirements.txt
python run.py --quick       # short check, ~5 min
python run.py               # full study, 25-50 min on a GPU
python run.py --skip-deep   # classical models only, no TensorFlow
```

Or use `hydraulic_health_monitoring.ipynb` in Colab/Kaggle. The results in `outputs/` come from a full run on Kaggle (24.5 min).

## Files

| File | Contents |
|---|---|
| `run.py` | full pipeline |
| `hydraulic_health/data.py` | download, resampling, labels, block split |
| `hydraulic_health/classical.py` | feature extraction and classical models |
| `hydraulic_health/deep.py` | CNN, sensor-failure layer, Grad-CAM, TFLite conversion |
| `hydraulic_health/evaluation.py` | metrics, stress tests, figures |
| `outputs/` | tables, figures, TFLite and Keras models |
| `report/` | short project report (PDF) |

## Limitations

- Public laboratory dataset from one test rig, not plant data
- Sensor failures and noise are simulated
- The accumulator check needs a better model before it could be trusted

## Copyright

© Wazeer Ahmed Khan. All rights reserved. See [LICENSE](LICENSE).
