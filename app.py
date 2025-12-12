from flask import Flask, render_template, request
import joblib
import os
import traceback

app = Flask(__name__, template_folder="templates")

# Load model and vectorizer safely
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
VECT_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")

model = None
vectorizer = None

def safe_load():
    global model, vectorizer
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print("Failed to load model.pkl:", e)
        traceback.print_exc()
    try:
        vectorizer = joblib.load(VECT_PATH)
    except Exception as e:
        print("Failed to load vectorizer.pkl:", e)
        traceback.print_exc()

safe_load()

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    user_text = ""
    error = ""
    if request.method == "POST":
        try:
            user_text = request.form.get("user_input", "")
            if not user_text:
                prediction = "Please enter text to classify."
            else:
                if vectorizer is None or model is None:
                    prediction = "Model or vectorizer not loaded on server."
                else:
                    vect_text = vectorizer.transform([user_text])
                    pred = model.predict(vect_text)[0]
                    prediction = f"Predicted Label: {pred}"
        except Exception as e:
            error = str(e)
            traceback.print_exc()
    return render_template("index.html", prediction=prediction, user_text=user_text, error=error)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # When running locally for testing, you can set debug=True
    app.run(host="0.0.0.0", port=port)
