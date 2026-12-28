import joblib
from flask import Flask,request
import json
import pandas as pd
with open('options.json','r') as file:
    t=json.load(file)

model=joblib.load('car_price_model.pkl')

print(len(t))
car_company=''.join(f'<option value={val}>{val}</option>' for val in t['car_company'])
namec=''.join(f'<option value={val}>{val}</option>' for val in t['name'])
fuel=''.join(f'<option value={val}>{val}</option>' for val in t['fuel'])
seller_type=''.join(f'<option value={val}>{val}</option>' for val in t['seller_type'])
transmission=''.join(f'<option value={val}>{val}</option>' for val in t['transmission'])
owner=''.join(f'<option value={val}>{val}</option>' for val in t['owner'])



app=Flask(__name__)
@app.route('/')
def home():
    return f'''
    <html>
    <head>
    <title>Car Price Predictor</title>
    </head>
    <body>
        <h1>Car Price Predictor</h1>
        <form action="/predict" method="POST">

            <label>Car Name:</label>
            <select name="namec" required>
                {namec}
            </select><br><br>

            <label>Year Of Manufacture:</label>
            <input type="number" name="year" required><br><br>

            <label>Kilometers Driven:</label>
            <input type="number" name="km" required><br><br>

            <label>Company Of Car:</label>
            <select name="car_company" required>
                {car_company}
            </select><br><br>

            <label>Fuel Type:</label>
            <select name="fuel" required>
                {fuel}
            </select><br><br>

            <label>Seller Type:</label>
            <select name="seller_type" required>
                {seller_type}
            </select><br><br>

            <label>Transmission:</label>
            <select name="transmission" required>
                {transmission}
            </select><br><br>

            <label>Owner:</label>
            <select name="owner" required>
                {owner}
            </select><br><br>

            <label>Mileage (kmpl / km/kg):</label>
            <input type="number" step="0.01" name="mileage" required><br><br>

            <label>Engine (CC):</label>
            <input type="number" step="0.01" name="engine" required><br><br>

            <label>Max Power (bhp):</label>
            <input type="number" step="0.01" name="max_power" required><br><br>

            <label>Seats:</label>
            <input type="number" step="1" name="seats" required><br><br>

            <button type="submit">Predict Price</button>
        </form>
    </body>
    </html>
    '''


@app.route('/predict',methods=['POST'])
def pred():
    input_data = pd.DataFrame({'name': [request.form.get('namec')],'year': [int(request.form.get('year'))],'km_driven': [int(request.form.get('km'))],'fuel': [request.form.get('fuel')],'seller_type': [request.form.get('seller_type')],'transmission': [request.form.get('transmission')],'owner': [request.form.get('owner')],'mileage': [float(request.form.get('mileage'))],'engine': [float(request.form.get('engine'))],'max_power': [float(request.form.get('max_power'))],'seats': [float(request.form.get('seats'))],'car_company': [request.form.get('car_company')]})
    input_data['year']=2020-(2026-input_data['year'])
    prediction = model.predict(input_data)[0]*1.25

    return f"""
    <!DOCTYPE html>
    <html>
    <head><title>Prediction Result</title></head>
    <body>
        <h2>Predicted Car Price</h2>
        <p><b>Estimated Price:</b> ₹{prediction:,.2f}</p>
        <a href="/">Predict Another Car</a>
    </body>
    </html>
    """
if(__name__ =='__main__'):
    app.run(debug=True)