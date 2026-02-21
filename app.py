from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained classifier
model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    status = "CRITICAL" if prediction == 1 else "STABLE"

    return jsonify({
        "status": status,
        "critical_probability": float(probability)
    })

if __name__ == "__main__":
    app.run(debug=True)