import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
import os

def preprocess():
    df = pd.read_csv("data/raw/patient_vitals.csv")

    # Detect high motion
    df["high_motion"] = df["motion"] > 1.0

    # Z-score outlier detection for heart rate
    df["hr_z"] = (df["heart_rate"] - df["heart_rate"].mean()) / df["heart_rate"].std()
    df["hr_outlier"] = df["hr_z"].abs() > 3

    # Remove HR outliers ONLY if not caused by motion
    df.loc[df["hr_outlier"] & ~df["high_motion"], "heart_rate"] = np.nan

    # Interpolate missing values
    df["heart_rate"] = df["heart_rate"].interpolate()

    # Smooth signals
    df["heart_rate_smooth"] = savgol_filter(df["heart_rate"], 31, 3)
    df["spo2_smooth"] = savgol_filter(df["spo2"], 31, 3)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/cleaned_vitals.csv", index=False)

    print("Preprocessing complete.")

if __name__ == "__main__":
    preprocess()
