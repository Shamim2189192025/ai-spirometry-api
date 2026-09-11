from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)


# =========================================================
# LOAD FINAL XGBOOST MODEL
# =========================================================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "xgboost_spirometry_final_robust_raw.pkl"
)

package = joblib.load(MODEL_PATH)

model = package["model"]
threshold = package["threshold"]
features = package["features"]

print("========================================")
print("FINAL XGBOOST MODEL LOADED")
print("========================================")
print("Features:", features)
print("Threshold:", threshold)


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():
    return "Smart Spirometer AI Server Running!"


# =========================================================
# PREDICTION
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        print("========== REQUEST RECEIVED ==========")

        data = request.get_json(force=True)

        print("JSON:", data)


        # =================================================
        # 8 INPUT PARAMETERS
        # =================================================

        patient = pd.DataFrame([{

            "Age": float(data["Age"]),

            "Sex": int(data["Sex"]),

            "Height": float(data["Height"]),

            "Weight": float(data["Weight"]),

            "Baseline_FEV1_L": float(data["FEV1"]),

            "Baseline_FVC_L": float(data["FVC"]),

            "Baseline_FEV1_FVC_Ratio":
                float(data["FEV1_FVC_Ratio"]),

            "Baseline_PEF_Ls":
                float(data["PEF"])

        }])


        # =================================================
        # EXACT FEATURE ORDER
        # =================================================

        patient = patient[features]

        print("Patient data:")
        print(patient)


        # =================================================
        # MODEL PROBABILITY
        # =================================================

        probability = model.predict_proba(patient)[0]


        # =================================================
        # NEW MODEL LABEL MAPPING
        # 0 = Non-obstructive
        # 1 = Obstructive
        # =================================================

        p_non_obstructive = probability[0]
        p_obstructive = probability[1]


        # =================================================
        # APPLY THRESHOLD
        # =================================================

        if p_obstructive >= threshold:
            result = "Obstructive"
        else:
            result = "Non-obstructive"


        # =================================================
        # RESPONSE
        # =================================================

        response = {

            "success": True,

            "Prediction": result,

            "Obstructive_Probability":
                float(p_obstructive),

            "Non_obstructive_Probability":
                float(p_non_obstructive),

            "Threshold":
                float(threshold)

        }

        print("RESPONSE:", response)

        return jsonify(response)


    except Exception as e:

        print("ERROR:", str(e))

        return jsonify({

            "success": False,

            "error": str(e)

        }), 400


# =========================================================
# RUN SERVER
# =========================================================

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 10000)
    )

    app.run(
        host="0.0.0.0",
        port=port
    )