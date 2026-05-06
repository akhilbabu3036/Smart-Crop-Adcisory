import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv(r'D:\FYP\dataset\fertilizer_recommendation.csv')

# Features for yield prediction
yield_features = [
    'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
    'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
    'Temperature', 'Humidity', 'Rainfall', 'Crop_Type', 'Season'
]

# Encode categorical
le_crop = LabelEncoder()
le_season = LabelEncoder()
df['Crop_enc'] = le_crop.fit_transform(df['Crop_Type'])
df['Season_enc'] = le_season.fit_transform(df['Season'])

# Prepare features
feature_cols_yield = [
    'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
    'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
    'Temperature', 'Humidity', 'Rainfall', 'Crop_enc', 'Season_enc'
]

X = df[feature_cols_yield]
y = df['Yield_Last_Season']  # Target: yield in tons/hectare

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

yield_model = RandomForestRegressor(n_estimators=100, random_state=42)
yield_model.fit(X_train, y_train)

# Evaluate
y_pred = yield_model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Yield Model MAE: {mae:.2f} tons/hectare")
print(f"Yield Model R² Score: {r2:.4f}")

# Save model and encoders
joblib.dump(yield_model, 'yield_model.pkl')
joblib.dump({'crop': le_crop, 'season': le_season}, 'yield_encoders.pkl')
print("✅ Yield model saved!")