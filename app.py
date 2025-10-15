
from flask import Flask, render_template, request, jsonify
import numpy as np, pickle, os
app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.pkl")
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    model = None
    print("Model load error:", e)
@app.route("/", methods=["GET","POST"])
def index():
    prediction = None
    error = None
    if request.method == "POST":
        try:
            attendance = float(request.form.get("attendance",0))
            assignment = float(request.form.get("assignment",0))
            test_score = float(request.form.get("test_score",0))
            previous = float(request.form.get("previous",0))
            X = np.array([[attendance, assignment, test_score, previous]])
            if model is None:
                error = "Model not loaded."
            else:
                pred = model.predict(X)[0]
                pred = max(0, min(100, pred))
                prediction = f"{pred:.2f}"
        except Exception as e:
            error = "Invalid input. Please enter numbers."
    return render_template("index.html", prediction=prediction, error=error)
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    try:
        X = np.array([[
            float(data.get("attendance",0)),
            float(data.get("assignment",0)),
            float(data.get("test_score",0)),
            float(data.get("previous",0))
        ]])
        if model is None:
            return jsonify({"error":"model not loaded"}), 500
        pred = model.predict(X)[0]; pred = max(0,min(100,pred))
        return jsonify({"prediction": round(float(pred),2)})
    except Exception as e:
        return jsonify({"error":"invalid input"}), 400
if __name__ == "__main__":
    app.run(debug=True)
