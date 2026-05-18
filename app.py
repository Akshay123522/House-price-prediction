from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("best_house_price_model.pkl")

# Load training columns
model_columns = joblib.load("model_columns.pkl")

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    # Create dictionary from form values
    input_data = {
        'OverallQual': float(request.form['OverallQual']),
        'GrLivArea': float(request.form['GrLivArea']),
        'GarageCars': float(request.form['GarageCars']),
        'TotalBsmtSF': float(request.form['TotalBsmtSF']),
        'FullBath': float(request.form['FullBath']),

        # Categorical Features
        'MSZoning': request.form['MSZoning'],
        'Utilities': request.form['Utilities'],
        'BldgType': request.form['BldgType'],
        'Heating': request.form['Heating'],
        'KitchenQual': request.form['KitchenQual'],
        'SaleCondition': request.form['SaleCondition'],
        'LandSlope': request.form['LandSlope']
    }

    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # One-hot encoding
    df = pd.get_dummies(df)

    # Add missing columns
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    # Keep exact column order
    df = df[model_columns]

    # Prediction
    prediction = model.predict(df)

    output = round(prediction[0], 2)

    return render_template(
        'index.html',
        prediction_text=f'Estimated House Price: ${output}'
    )


if __name__ == "__main__":
    app.run(debug=True)