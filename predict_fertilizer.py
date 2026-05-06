import joblib
import pandas as pd
import numpy as np

# Load the trained model and encoders
model = joblib.load('fertilizer_recommender_model.pkl')
encoders = joblib.load('label_encoders.pkl')

# New farm data (CHANGE THESE VALUES for different farms)
new_farm = {
    'Nitrogen_Level': 61,
    'Phosphorus_Level': 44,
    'Potassium_Level': 84,
    'Soil_pH': 6.07,
    'Soil_Moisture': 34.98,
    'Organic_Carbon': 0.32,
    'Temperature': 19.84,
    'Humidity': 83.31,
    'Rainfall': 1693.22,
    'Soil_Type': 'Clay',
    'Crop_Type': 'Cotton',
    'Crop_Growth_Stage': 'Harvest',
    'Season': 'Kharif',
    'Irrigation_Type': 'Canal',
    'Previous_Crop': 'Wheat',
    'Region': 'South'
}

# Convert to DataFrame
new_farm_df = pd.DataFrame([new_farm])

# Apply the same encoding
for col, encoder in encoders.items():
    if col in new_farm_df.columns:
        try:
            new_farm_df[col + '_enc'] = encoder.transform(new_farm_df[col])
        except ValueError:
            print(f"Warning: Unknown value in {col}, using -1")
            new_farm_df[col + '_enc'] = -1

# Define feature columns (same order as training)
feature_cols = [
    'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
    'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
    'Temperature', 'Humidity', 'Rainfall'
]

# Add encoded column names
for col in encoders.keys():
    feature_cols.append(col + '_enc')

# Prepare features
X_new = new_farm_df[feature_cols]

# Make prediction
prediction = model.predict(X_new)[0]

# Show results
print("\n" + "="*50)
print("🌾 FARM INPUT DATA")
print("="*50)
print(f"Crop:              {new_farm['Crop_Type']}")
print(f"Soil Type:         {new_farm['Soil_Type']}")
print(f"Nitrogen (N):      {new_farm['Nitrogen_Level']} mg/kg")
print(f"Phosphorus (P):    {new_farm['Phosphorus_Level']} mg/kg")
print(f"Potassium (K):     {new_farm['Potassium_Level']} mg/kg")
print(f"Soil pH:           {new_farm['Soil_pH']}")
print(f"Soil Moisture:     {new_farm['Soil_Moisture']}%")
print(f"Temperature:       {new_farm['Temperature']}°C")
print(f"Humidity:          {new_farm['Humidity']}%")
print(f"Rainfall:          {new_farm['Rainfall']} mm")
print(f"Season:            {new_farm['Season']}")
print(f"Growth Stage:      {new_farm['Crop_Growth_Stage']}")

print("\n" + "="*50)
print("✅ RECOMMENDATION")
print("="*50)
print(f"Apply: {prediction}")
print("="*50)