import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv(r'D:\FYP\dataset\fertilizer_recommendation.csv')

# Features for irrigation prediction
irrigation_features = [
    'Soil_Moisture', 'Soil_pH', 'Temperature', 'Humidity',
    'Rainfall', 'Crop_Growth_Stage', 'Season', 'Crop_Type'
]

# Encode categorical features
categorical_irr = ['Crop_Growth_Stage', 'Season', 'Crop_Type']
label_encoders_irr = {}

for col in categorical_irr:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])
    label_encoders_irr[col] = le

# Prepare features
feature_cols_irr = ['Soil_Moisture', 'Soil_pH', 'Temperature', 'Humidity', 
                    'Rainfall'] + [col + '_enc' for col in categorical_irr]

X = df[feature_cols_irr]
y = df['Irrigation_Type']  # Target: Canal, Sprinkler, Drip, Rainfed

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

irrigation_model = DecisionTreeClassifier(max_depth=5, random_state=42)
irrigation_model.fit(X_train, y_train)

# Evaluate
y_pred = irrigation_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Irrigation Model Accuracy: {accuracy:.4f}")

# Save model
joblib.dump(irrigation_model, 'irrigation_model.pkl')
joblib.dump(label_encoders_irr, 'irrigation_encoders.pkl')
print("✅ Irrigation model saved!")