from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('rf_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [float(x) for x in request.form.values()]
    final_features = np.array([features])
    prediction = model.predict(final_features)[0]

    if prediction == 1:
        result = "Pasien berisiko terkena penyakit jantung"
    else:
        result = "Pasien tidak berisiko penyakit jantung"

    return render_template('index.html',
                           prediction_text=result,
                           show_images=True)

if __name__ == "__main__":
    app.run(debug=True)
