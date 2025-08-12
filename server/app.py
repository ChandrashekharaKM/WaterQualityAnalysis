import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback

# Initialize the Flask application
app = Flask(__name__)
# Enable Cross-Origin Resource Sharing (CORS)
CORS(app)

# --- 1. MODEL, SCALER, AND FEATURE LIST LOADING ---

try:
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    all_model_results = joblib.load('all_model_results.pkl')
    print("Model, scaler, feature list, and performance results loaded successfully.")
except FileNotFoundError:
    model = scaler = feature_names = all_model_results = None
    print("Error: Model artifacts not found. Please run the 'train_and_compare_models.py' script first.")


# --- 2. ADVANCED PARAMETER DEFINITIONS ---

PARAMETER_INFO = {
    'ph': {'ranges': {'good': [6.5, 8.5]}, 'penalty': 40, 'recommendation': 'pH is outside the safe range (6.5-8.5), which can cause pipe corrosion.'},
    'Turbidity': {'ranges': {'good': [0, 5]}, 'penalty': 40, 'recommendation': 'High turbidity can hide harmful bacteria and viruses.'},
    'Nitrate': {'ranges': {'good': [0, 10]}, 'penalty': 40, 'recommendation': 'High nitrate levels are a risk, especially for infants.'},
    'Chloramines': {'ranges': {'good': [0, 4]}, 'penalty': 30, 'recommendation': 'Disinfectant level is too low, risking contamination.'},
    'Trihalomethanes': {'ranges': {'good': [0, 80]}, 'penalty': 30, 'recommendation': 'Disinfection byproducts are above the recommended limit.'},
    'Solids': {'ranges': {'good': [0, 1000]}, 'penalty': 10, 'recommendation': 'High solids can affect the taste of the water.'},
    'Hardness': {'ranges': {'good': [0, 150]}, 'penalty': 5, 'recommendation': 'Water is very hard, which can cause scaling.'},
    'Sulfate': {'ranges': {'good': [0, 250]}, 'penalty': 10, 'recommendation': 'High sulfate can affect taste and have a laxative effect.'},
    'Conductivity': {'ranges': {'good': [0, 400]}, 'penalty': 5, 'recommendation': 'Conductivity is high, indicating a high mineral content.'},
    'Organic_carbon': {'ranges': {'good': [0, 10]}, 'penalty': 15, 'recommendation': 'High organic carbon can lead to the formation of harmful byproducts.'},
    'Dissolved_Oxygen': {'ranges': {'good': [6, 12]}, 'penalty': 5, 'recommendation': 'Dissolved oxygen is low, which can affect taste and indicate source water issues.'},
    'Temperature': {'ranges': {'good': [10, 20]}, 'penalty': 5, 'recommendation': 'Temperature is outside the ideal range for taste.'},
    'Salinity': {'ranges': {'good': [0, 0.5]}, 'penalty': 10, 'recommendation': 'Salinity is high, which will affect the taste.'}
}
ALL_FEATURES = list(PARAMETER_INFO.keys())


# --- 3. HELPER FUNCTION FOR PREDICTION LOGIC ---

def process_single_row(data):
    """Contains the core logic to process one row of water data."""
    try:
        processed_data = {}
        for key, value in data.items():
            if key in ALL_FEATURES and value is not None and value != '':
                processed_data[key] = float(value)

        # Check for raw features needed for engineering
        required_raw_features = ['ph', 'Hardness', 'Solids', 'Conductivity', 'Organic_carbon', 'Chloramines']
        missing_raw = [f for f in required_raw_features if f not in processed_data]
        if missing_raw:
             return {
                'status': 'Error', 
                'purity': 0, 
                'recommendations': [f"Missing required input data for: {', '.join(missing_raw)}"]
            }

        df_input = pd.DataFrame([processed_data])
        
        # Perform feature engineering
        df_input['ph_hardness_interaction'] = df_input['ph'] * df_input['Hardness']
        df_input['solids_conductivity_ratio'] = df_input['Solids'] / (df_input['Conductivity'] + 1e-6)
        df_input['organic_chloramine_ratio'] = df_input['Organic_carbon'] / (df_input['Chloramines'] + 1e-6)
        
        # Ensure all columns the model was trained on are present, in the correct order
        df_input = df_input.reindex(columns=feature_names, fill_value=0)

        input_scaled = scaler.transform(df_input)
        model_probability = model.predict_proba(input_scaled)[0][1] * 100

        final_score = model_probability
        recommendations = []
        for key, info in PARAMETER_INFO.items():
            value = processed_data.get(key, 999)
            is_good = False
            if len(info['ranges']['good']) > 1:
                if info['ranges']['good'][0] <= value <= info['ranges']['good'][1]: is_good = True
            else:
                if value <= info['ranges']['good'][1]: is_good = True
            if not is_good:
                final_score -= info['penalty']
                recommendations.append(info['recommendation'])
        
        final_score = max(0, final_score)

        if final_score >= 90: status = "Excellent"
        elif final_score >= 75: status = "Good"
        elif final_score >= 50: status = "Caution"
        else: status = "Unsafe"
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            importances = model.coef_[0]
        
        importance_data = sorted(zip(feature_names, abs(importances)), key=lambda x: x[1], reverse=True)
        
        return {
            'purity': float(final_score),
            'status': status,
            'recommendations': recommendations,
            'featureImportance': [{'feature': name, 'importance': float(imp)} for name, imp in importance_data]
        }
    except (ValueError, TypeError, KeyError) as e:
        return {'status': 'Error', 'purity': 0, 'recommendations': [f"Invalid data format in row: {str(e)}"]}


# --- 4. API ENDPOINTS ---

@app.route('/predict', methods=['POST'])
def predict():
    if not all([model, scaler, feature_names]):
        return jsonify({"error": "Model not loaded."}), 500
    try:
        data = request.get_json()
        result = process_single_row(data)
        return jsonify(result)
    except Exception:
        print(traceback.format_exc())
        return jsonify({"error": "An internal server error occurred."}), 500

@app.route('/model_performance', methods=['GET'])
def model_performance():
    if all_model_results is None:
        return jsonify({"error": "Performance results not found."}), 500
    return jsonify(all_model_results.to_dict(orient='records'))


# --- 5. RUN THE FLASK APP ---

if __name__ == '__main__':
    app.run(debug=True, port=5000)
