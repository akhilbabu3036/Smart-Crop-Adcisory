"""
Pest Detector Class - Reusable for Flask Integration
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import os
from io import BytesIO

class PestDetector:
    def __init__(self, model_path='models/best_pest_model.pth', 
                 class_names_path='models/pest_class_names.json'):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🐛 Initializing Pest Detector on: {self.device}")
        
        # Load class names
        try:
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
            print(f"   Loaded {len(self.class_names)} pest classes")
        except:
            self.class_names = ['Aphids', 'Spider Mites', 'Whitefly', 'Thrips', 'Caterpillar']
        
        # Build and load model
        self.model = self._load_model(model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print("✅ Pest Detector ready!")
    
    def _load_model(self, model_path):
        """Load the trained model"""
        num_classes = len(self.class_names)
        
        # Try to load model info
        try:
            with open('models/model_info.json', 'r') as f:
                model_info = json.load(f)
                model_name = model_info.get('model_name', 'resnet50')
        except:
            model_name = 'resnet50'
        
        # Build model architecture
        if model_name == 'resnet50':
            model = models.resnet50(weights=None)
            in_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
        elif model_name == 'efficientnet_b3':
            model = models.efficientnet_b3(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
        else:
            model = models.resnet18(weights=None)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        return model
    
    def predict(self, image_input):
        """
        Predict pest from image input (file path, PIL Image, or bytes)
        
        Args:
            image_input: Can be file path (str), PIL Image, or bytes
        Returns:
            Dictionary with prediction results
        """
        # Handle different input types
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, bytes):
            image = Image.open(BytesIO(image_input)).convert('RGB')
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError("Input must be file path, PIL Image, or bytes")
        # Preprocess
        try:
            original_size = image.size
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            pest_name = self.class_names[predicted.item()]
            confidence_score = confidence.item() * 100
            
            # Get treatment recommendation
            treatment = self._get_treatment(pest_name)
            
            return {
                'success': True,
                'pest': pest_name,
                'confidence': round(confidence_score, 2),
                'treatment': treatment,
                'is_pest': True,
                'image_size': original_size
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }

    def _get_treatment(self, pest_name):
        """Get treatment recommendation based on pest"""
        name_lower = pest_name.lower()
        
        treatments = {
            'aphid': '🌿 Spray with neem oil or insecticidal soap. Introduce ladybugs. Use water spray to dislodge.',
            'aphids': '🌿 Spray with neem oil or insecticidal soap. Introduce ladybugs. Use water spray to dislodge.',
            'spider_mite': '💧 Increase humidity. Apply miticide or neem oil. Prune heavily infested leaves.',
            'spider_mites': '💧 Increase humidity. Apply miticide or neem oil. Prune heavily infested leaves.',
            'whitefly': '🟡 Use yellow sticky traps. Apply neem oil. Vacuum adult whiteflies.',
            'whiteflies': '🟡 Use yellow sticky traps. Apply neem oil. Vacuum adult whiteflies.',
            'thrip': '🔵 Apply spinosad or insecticidal soap. Remove weeds. Use blue sticky traps.',
            'thrips': '🔵 Apply spinosad or insecticidal soap. Remove weeds. Use blue sticky traps.',
            'caterpillar': '🐛 Handpick caterpillars. Apply Bt (Bacillus thuringiensis). Use neem oil.',
            'mealybug': '🍷 Apply rubbing alcohol with cotton swab. Use insecticidal soap.',
            'scale': '🪚 Scrape off manually. Apply horticultural oil.',
            'leafminer': '🍃 Remove affected leaves. Apply neem oil. Use yellow sticky traps.',
            'grasshopper': '🦗 Use insect netting. Apply neem oil. Introduce birds.',
            'beetle': '🪲 Handpick adults. Use row covers. Apply insecticidal soap.',
            'jassid': '🟨 Use yellow sticky traps. Apply neem oil. Maintain field hygiene.',
            'borer': '🐛 Remove affected plant parts. Apply Bt. Use pheromone traps.'
        }
        
        for key, treatment in treatments.items():
            if key in name_lower:
                return treatment
        
        return "👨‍🌾 Consult local agricultural expert for specific pest control recommendations."