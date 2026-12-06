# Improving Multi-Sensor IoT Fault Analysis Through Fault-Aware Feature Engineering

Fault-aware feature engineering for anomaly classification on multi-sensor IoT data, evaluated with Random Forest and XGBoost under experiment-wise validation on the Skoltech Anomaly Benchmark (SKAB).

## About

**Improving Multi-Sensor IoT Fault Analysis Through Fault-Aware Feature Engineering** is a project that studies how the choice of input features affects fault and anomaly classification in multi-sensor IoT systems. A sensor can keep reporting plausible values while it drifts, sticks, becomes noisy, or stops agreeing with related sensors, so a single raw reading is often not enough. This project builds temporal, statistical, individual fault-aware and cross-sensor features from earlier observations only, expanding 8 raw sensor channels to 110 features. It compares Random Forest and XGBoost on six cumulative feature configurations (A1–A6), using ten GroupShuffleSplit partitions so that no experiment appears in both training and test data. Paired Wilcoxon signed-rank tests with Holm adjustment check whether the differences are meaningful.

## Features

* Leakage-safe temporal, statistical, fault-aware and cross-sensor features (all windows use past observations only).
* Six-configuration ablation study (A1–A6) comparing 8 to 110 features.
* Random Forest and XGBoost inside scikit-learn pipelines with median imputation.
* Experiment-wise validation: 10 × GroupShuffleSplit (seeds 42–51, 25% test).
* Metrics: accuracy, precision, recall, F1, macro F1 and ROC-AUC.
* Holm-adjusted paired Wilcoxon tests for statistical significance.
* Fully reproducible in a single Jupyter / Google Colab notebook.

## Dataset

* **Skoltech Anomaly Benchmark (SKAB)**: 37,459 observations, 34 experiments, 8 sensor channels
* Sensors: Accelerometer1RMS, Accelerometer2RMS, Current, Pressure, Temperature, Thermocouple, Voltage, Volume Flow RateRMS
* Target: binary anomaly label; `experiment_id` is used as the group for validation

## Requirements

* **Operating System:** Windows 10/11, Ubuntu or macOS (any system that runs Python)
* **Language:** Python 3.8 or later
* **Libraries:** pandas, NumPy, scikit-learn, XGBoost, SciPy, statsmodels, Matplotlib, Seaborn
* **Environment:** Jupyter Notebook or Google Colab
* **Version Control:** Git
* **IDE (optional):** VS Code with the Jupyter extension

Install the dependencies:

```bash
pip install pandas numpy scikit-learn xgboost scipy statsmodels matplotlib seaborn
```

## How to Run

1. Clone the repository and place the SKAB data files as described in the first notebook cell.
2. Open `MLMOD.ipynb` in Jupyter or Google Colab.
3. Run all cells in order to build the features, run the ten-seed validation, the ablation study and the significance tests.

## System Architecture

![alt text](C:\Users\admin\Projectwork1\img\architecture.png)

Pipeline: SKAB data → pre-processing → feature engineering (temporal, statistical, fault-aware, cross-sensor) → feature sets A1–A6 → median imputer + Random Forest / XGBoost → experiment-wise validation → evaluation and significance tests.

## Output

**Output 1 – Ablation Study (mean F1 across A1–A6)**

![alt text](C:\Users\admin\Projectwork1\img\output1.png)

**Output 2 – Repeated Validation (F1 by feature group)**

![alt text](C:\Users\admin\Projectwork1\img\output2.png)

**Output 3 – Final Model Comparison**

![alt text](C:\Users\admin\Projectwork1\img\output3.png)

**Output 4 – Feature Importance (XGBoost, A3)**

![alt text](C:\Users\admin\Projectwork1\img\output4.png)

**Best result (XGBoost, A6 Final Cross-Sensor, mean of 10 splits):**

| Metric | Value |
|---|---|
| Accuracy | 0.8112 |
| Precision | 0.8142 |
| Recall | 0.5993 |
| F1-score | 0.6800 ± 0.1444 |
| ROC-AUC | 0.7946 |

For comparison, XGBoost on raw features (A1) reaches a mean F1 of 0.6285, and Random Forest peaks at 0.6544 with raw + statistical features (A3).

## Results and Impact

Engineered temporal, statistical and fault-aware features clearly improve experiment-wise anomaly classification over raw sensor values, and Holm-adjusted tests confirm the gain for both classifiers. XGBoost with the final cross-sensor set gave the highest mean F1 (0.6800), but its margin over raw + statistical features (0.6787) is very small and not statistically significant, so the extra value of the fault-aware group should be read with caution.

The project supports careful feature engineering for reliable fault detection in IoT and industrial monitoring, which contributes to **SDG 9 (Industry, Innovation and Infrastructure)**, **SDG 11 (Sustainable Cities and Communities)** and **SDG 12 (Responsible Consumption and Production)**.

**Limitations:** a single public benchmark with 34 experiment groups; overlapping test sets across seeds, so the statistical tests are exploratory; deployment latency, memory and energy were not measured.

## Articles published / References

1. T. Zhang, Q. Zhao, and Y. Nakamoto, “Faulty sensor data detection in wireless sensor networks using logistical regression,” in *Proc. IEEE ICDCSW*, 2017.
2. K. Yadav, P. Gupta, and A. Verma, “Predictive analytics for fault detection in smart city street lights using machine learning,” *Smart Cities and Society*, vol. 4, no. 1, pp. 77–88, Jan. 2025.
3. J. Shen, M. Morrison, H. Miao, and F. Gu, “Harnessing deep learning for fault detection in Industry 4.0: A multimodal approach,” in *Proc. IEEE CogMI*, 2024.
4. R. Meena Prakash et al., “Industrial IoT architecture for equipment health monitoring and predictive fault detection using ML models,” in *Proc. IEEE ICAAIC*, 2025.
5. J. Borah et al., “FedEI: Fault detection and ensemble iterative inference for low-cost air quality sensor data,” *IEEE Sensors J.*, 2026.
6. S. Saha and U. Kar, “Signal-based position sensor fault diagnosis applied to PMSM drives for fault-tolerant operation in electric vehicles,” *World Electric Vehicle J.*, vol. 14, no. 5, Art. 123, May 2023.


