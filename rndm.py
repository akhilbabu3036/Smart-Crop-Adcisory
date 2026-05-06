import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Step 1: Load data
df = pd.read_csv(r'D:\FYP\dataset\fertilizer_recommendation.csv')
print("✅ Data loaded successfully")

# Step 2: Define numeric features
numeric_features = [
    'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
    'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
    'Temperature', 'Humidity', 'Rainfall'
]

# Step 3: Encode categorical features
categorical_features = [
    'Soil_Type', 'Crop_Type', 'Crop_Growth_Stage', 
    'Season', 'Irrigation_Type', 'Previous_Crop', 'Region'
]

# Apply encoding
encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"✅ Encoded {col}")

joblib.dump(encoders, 'label_encoders.pkl')
print("✅ Saved label_encoders.pkl")

# Step 4: Prepare features and target
feature_cols = numeric_features + [col + '_enc' for col in categorical_features]
X = df[feature_cols]
y = df['Recommended_Fertilizer']

# Step 5: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Training: {len(X_train)} samples")
print(f"✅ Testing: {len(X_test)} samples")

# Step 6: Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Step 7: Evaluate
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
print("\n📊 Detailed Report:")
print(classification_report(y_test, y_pred))

# Step 8: Feature importance (which factors matter most?)
importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🔑 Most Important Features:")
print(importance.head(10))

# Step 9: Save the model
joblib.dump(rf, 'fertilizer_recommender_model.pkl')
print("\n✅ Saved fertilizer_recommender_model.pkl")