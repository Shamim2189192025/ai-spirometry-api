from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ==============================
# LOAD FINAL XGBOOST MODEL
# ==============================

package = joblib.load("xgboost_spirometry_obstructive.pkl")

model = package["model"]
threshold = package["threshold"]
features = package["features"]


# ==============================
# HOME
# ==============================

@app.route("/")
def home():
    return "Smart Spirometer AI Server Running!"


# ==============================
# PREDICTION
# ==============================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        print("========== REQUEST RECEIVED ==========")

        data = request.get_json(force=True)

        print("JSON:", data)

        # ==============================
        # 8 INPUT PARAMETERS
        # ==============================

        patient = pd.DataFrame([{
            "Age": float(data["Age"]),
            "Sex": int(data["Sex"]),
            "Height": float(data["Height"]),
            "Weight": float(data["Weight"]),
            "FEV1": float(data["FEV1"]),
            "FVC": float(data["FVC"]),
            "FEV1/FVC Ratio": float(data["FEV1_FVC_Ratio"]),
            "PEF": float(data["PEF"])
        }])

        # EXACT feature order used during training
        patient = patient[features]

        # ==============================
        # MODEL PROBABILITY
        # ==============================

        probability = model.predict_proba(patient)[0]

        # 0 = Obstructive
        # 1 = Non-obstructive

        p_obstructive = probability[0]
        p_non_obstructive = probability[1]

        # ==============================
        # APPLY OPTIMAL THRESHOLD
        # ==============================

        if p_obstructive >= threshold:
            result = "Obstructive"
        else:
            result = "Non-obstructive"

        # ==============================
        # RESPONSE
        # ==============================

        return jsonify({
            "success": True,
            "Prediction": result,
            "Obstructive_Probability": float(p_obstructive),
            "Non_obstructive_Probability": float(p_non_obstructive),
            "Threshold": float(threshold)
        })

    except Exception as e:

        print("ERROR:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ==============================
# RUN SERVER
# ==============================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    app.run(
        host="0.0.0.0",
        port=port
    )