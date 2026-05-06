import joblib
import pandas as pd
import numpy as np

class CropAdvisorySystem:
    def __init__(self):
        print("Loading models...")
        self.fertilizer_model = joblib.load('fertilizer_recommender_model.pkl')
        self.fertilizer_encoders = joblib.load('label_encoders.pkl')
        self.irrigation_model = joblib.load('irrigation_model.pkl')
        self.irrigation_encoders = joblib.load('irrigation_encoders.pkl')
        self.yield_model = joblib.load('yield_model.pkl')
        self.yield_encoders = joblib.load('yield_encoders.pkl')
        print("✅ All models loaded!")
    
    def get_recommendations(self, farm_data):
        """
        farm_data: dictionary with all field parameters
        Returns: complete advisory
        """
        df = pd.DataFrame([farm_data])
        
        # 1. FERTILIZER RECOMMENDATION
        for col, encoder in self.fertilizer_encoders.items():
            if col in df.columns:
                try:
                    df[col + '_enc'] = encoder.transform(df[col])
                except:
                    df[col + '_enc'] = 0
        
        fert_features = [
            'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
            'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
            'Temperature', 'Humidity', 'Rainfall'
        ]
        for col in self.fertilizer_encoders.keys():
            fert_features.append(col + '_enc')
        
        for feat in fert_features:
            if feat not in df.columns:
                df[feat] = 0
        
        fertilizer = self.fertilizer_model.predict(df[fert_features])[0]
        
        # 2. IRRIGATION ADVICE
        df_irr = pd.DataFrame([farm_data])
        for col, enc in self.irrigation_encoders.items():
            if col in df_irr.columns:
                try:
                    df_irr[col + '_enc'] = enc.transform(df_irr[col])
                except:
                    df_irr[col + '_enc'] = -1
        
        irr_feats = ['Soil_Moisture', 'Soil_pH', 'Temperature', 'Humidity', 'Rainfall', 'Crop_Growth_Stage_enc', 'Season_enc', 'Crop_Type_enc']
        for feat in irr_feats:
            if feat not in df_irr.columns:
                df_irr[feat] = -1
                
        irrigation = self.irrigation_model.predict(df_irr[irr_feats])[0]
        
        # 3. YIELD PREDICTION
        df_yield = pd.DataFrame([farm_data])
        try:
            df_yield['Crop_enc'] = self.yield_encoders['crop'].transform(df_yield['Crop_Type'])
        except:
            df_yield['Crop_enc'] = -1
            
        try:
            df_yield['Season_enc'] = self.yield_encoders['season'].transform(df_yield['Season'])
        except:
            df_yield['Season_enc'] = -1
            
        yield_feats = [
            'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
            'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
            'Temperature', 'Humidity', 'Rainfall', 'Crop_enc', 'Season_enc'
        ]
        for feat in yield_feats:
            if feat not in df_yield.columns:
                df_yield[feat] = -1
                
        yield_prediction = self.yield_model.predict(df_yield[yield_feats])[0]
        
        return {
            'fertilizer': fertilizer,
            'irrigation_method': irrigation,
            'expected_yield_tons_per_hectare': round(yield_prediction, 2),
            'soil_status': self._get_soil_status(farm_data)
        }
    
    def _get_soil_status(self, data):
        status = {}
        if data['Soil_pH'] < 5.5:
            status['pH'] = 'Acidic - Add lime'
        elif data['Soil_pH'] > 7.5:
            status['pH'] = 'Alkaline - Add sulfur'
        else:
            status['pH'] = 'Optimal'
        
        if data['Soil_Moisture'] < 30:
            status['moisture'] = 'Critical - Irrigate now'
        elif data['Soil_Moisture'] < 50:
            status['moisture'] = 'Low - Irrigate soon'
        else:
            status['moisture'] = 'Good'
        
        return status

# Test the system
if __name__ == "__main__":
    system = CropAdvisorySystem()
    
    # Test farm
    test_farm = {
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
    
    result = system.get_recommendations(test_farm)
    print("\n" + "="*50)
    print("🌾 CROP ADVISORY REPORT")
    print("="*50)
    print(f"📌 Recommended Fertilizer: {result['fertilizer']}")
    print(f"💧 Irrigation Method: {result['irrigation_method']}")
    print(f"📊 Expected Yield: {result['expected_yield_tons_per_hectare']} tons/hectare")
    print(f"🌱 Soil Status: {result['soil_status']}")
    print("="*50)