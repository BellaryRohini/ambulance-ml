import os

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    status = "CRITICAL" if prediction == 1 else "STABLE"

    # Create log entry
    log_entry = df.copy()
    log_entry["status"] = status
    log_entry["critical_probability"] = probability

    # Save log
    log_file = "prediction_logs.csv"
    if not os.path.exists(log_file):
        log_entry.to_csv(log_file, index=False)
    else:
        log_entry.to_csv(log_file, mode="a", header=False, index=False)

    return jsonify({
        "status": status,
        "critical_probability": float(probability)
    })