import numpy as np
import pandas as pd
import os

np.random.seed(42)

SECONDS = 1800  # 30 minutes

def generate_normal(patient_id):
    t = np.arange(SECONDS)

    heart_rate = np.random.normal(80, 5, SECONDS)
    spo2 = np.random.normal(98, 1, SECONDS)
    systolic = np.random.normal(120, 10, SECONDS)
    diastolic = np.random.normal(80, 5, SECONDS)
    motion = np.random.normal(0.2, 0.1, SECONDS)

    return pd.DataFrame({
        "timestamp": t,
        "patient_id": patient_id,
        "heart_rate": heart_rate,
        "spo2": spo2,
        "systolic": systolic,
        "diastolic": diastolic,
        "motion": motion,
        "scenario": "normal",
        "true_deterioration": 0
    })


def generate_deterioration(patient_id):
    t = np.arange(SECONDS)

    heart_rate = np.random.normal(85, 5, SECONDS)
    spo2 = np.random.normal(97, 1, SECONDS)
    systolic = np.random.normal(115, 10, SECONDS)
    diastolic = np.random.normal(75, 5, SECONDS)
    motion = np.random.normal(0.3, 0.1, SECONDS)

    true_deterioration = np.zeros(SECONDS)
    start = 900  # deterioration starts at 15 minutes

    for i in range(start, SECONDS):
        heart_rate[i] += (i - start) * 0.03
        spo2[i] -= (i - start) * 0.02
        systolic[i] -= (i - start) * 0.02
        true_deterioration[i] = 1

    return pd.DataFrame({
        "timestamp": t,
        "patient_id": patient_id,
        "heart_rate": heart_rate,
        "spo2": spo2,
        "systolic": systolic,
        "diastolic": diastolic,
        "motion": motion,
        "scenario": "deterioration",
        "true_deterioration": true_deterioration
    })


def generate_artifact(patient_id):
    t = np.arange(SECONDS)

    heart_rate = np.random.normal(78, 5, SECONDS)
    spo2 = np.random.normal(98, 1, SECONDS)
    systolic = np.random.normal(122, 10, SECONDS)
    diastolic = np.random.normal(82, 5, SECONDS)
    motion = np.random.normal(0.2, 0.1, SECONDS)

    for i in range(400, 450):
        heart_rate[i] += 50
        motion[i] += 2

    return pd.DataFrame({
        "timestamp": t,
        "patient_id": patient_id,
        "heart_rate": heart_rate,
        "spo2": spo2,
        "systolic": systolic,
        "diastolic": diastolic,
        "motion": motion,
        "scenario": "artifact",
        "true_deterioration": 0
    })


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)

    df1 = generate_normal(1)
    df2 = generate_deterioration(2)
    df3 = generate_artifact(3)

    final_df = pd.concat([df1, df2, df3])
    final_df.to_csv("data/raw/patient_vitals.csv", index=False)

    print("Synthetic dataset created.")
