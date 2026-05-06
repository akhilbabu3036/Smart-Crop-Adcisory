"""
Simple prediction script for plant disease detection
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import os

class DiseasePredictor:
    def __init__(self, model_path='best_disease_model.pth', class_names_path='class_names.json'):
        # Check for GPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load class names
        with open(class_names_path, 'r') as f:
            self.class_names = json.load(f)
        
        # Load model
        self.model = models.resnet50(weights=None)
        
        # Replace final layer
        num_classes = len(self.class_names)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.model.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Model loaded with {num_classes} classes")
    
    def predict(self, image_path):
        """Predict disease from image file"""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        disease = self.class_names[predicted.item()]
        confidence_score = confidence.item() * 100
        
        # Get top 3 predictions
        top3_probs, top3_indices = torch.topk(probabilities, 3)
        top3 = [(self.class_names[idx], prob.item() * 100) 
                for idx, prob in zip(top3_indices[0], top3_probs[0])]
        
        # Check if healthy
        is_healthy = 'healthy' in disease.lower()
        
        # Get treatment recommendation
        treatment = self._get_treatment(disease)
        
        return {
            'disease': disease,
            'confidence': confidence_score,
            'is_healthy': is_healthy,
            'treatment': treatment,
            'top3_predictions': top3
        }
    
    def _get_treatment(self, disease):
        """Get treatment recommendation based on disease name"""
        disease_lower = disease.lower()
        
        if 'healthy' in disease_lower:
            return "✅ Plant appears healthy. Continue regular care."
        elif 'blight' in disease_lower:
            return "Apply copper-based fungicide. Remove infected leaves. Ensure good air circulation."
        elif 'spot' in disease_lower:
            return "Use appropriate bactericide. Remove affected leaves. Avoid overhead watering."
        elif 'mildew' in disease_lower:
            return "Apply sulfur or neem oil. Increase air circulation. Remove infected plant parts."
        elif 'mold' in disease_lower:
            return "Improve ventilation. Apply fungicide containing chlorothalonil. Reduce humidity."
        elif 'rust' in disease_lower:
            return "Apply fungicide. Remove fallen leaves. Plant resistant varieties."
        elif 'mosaic' in disease_lower:
            return "Remove infected plants. Control insect vectors. Disinfect gardening tools."
        elif 'curl' in disease_lower:
            return "Remove infected plants. Control whitefly population. Use reflective mulches."
        elif 'mite' in disease_lower:
            return "Use insecticidal soap or neem oil. Increase humidity. Prune heavily infested areas."
        else:
            return "Consult local agricultural extension office for specific treatment recommendations."

# ============================================
# COMMAND LINE INTERFACE
# ============================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict_disease.py <image_path>")
        print("Example: python predict_disease.py leaf_image.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    # Initialize predictor
    predictor = DiseasePredictor()
    
    # Make prediction
    print(f"\n🔍 Analyzing: {image_path}")
    result = predictor.predict(image_path)
    
    # Display results
    print("\n" + "=" * 50)
    print("🌿 DISEASE DETECTION RESULTS")
    print("=" * 50)
    print(f"📌 Primary Diagnosis: {result['disease']}")
    print(f"📊 Confidence: {result['confidence']:.2f}%")
    print(f"💊 Treatment: {result['treatment']}")
    
    print("\n🏆 Top 3 Possibilities:")
    for i, (disease, conf) in enumerate(result['top3_predictions'], 1):
        print(f"   {i}. {disease}: {conf:.2f}%")
    
    if result['is_healthy']:
        print("\n✅ This plant appears HEALTHY!")
    else:
        print("\n⚠️ This plant shows signs of disease. Take action soon!")
    
    print("=" * 50)