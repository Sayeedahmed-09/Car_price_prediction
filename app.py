# app.py

from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained Lasso Regression model
model_path = 'lasso_regression_model.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        features = [float(x) for x in request.form.values()]
        final_features = np.array(features).reshape(1, -1)

        # Predict car price
        prediction = model.predict(final_features)[0]

        # Format price (example: ₹ 6.45 Lakhs)
        prediction_text = f"Estimated Car Price: ₹ {prediction:,.2f}"

        return render_template('index.html', prediction_text=prediction_text)

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error occurred: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
