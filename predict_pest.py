"""
Pest Detection Prediction Script
Use trained model to identify pests from images
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import argparse
import os
import sys

class PestDetector:
    def __init__(self, model_path='models/best_pest_model.pth', 
                 class_names_path='models/pest_class_names.json'):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔍 Initializing Pest Detector on: {self.device}")
        
        # Load class names
        try:
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
            print(f"✅ Loaded {len(self.class_names)} pest classes")
        except FileNotFoundError:
            print(f"⚠️ Class names file not found at {class_names_path}")
            self.class_names = ['Aphids', 'Spider Mites', 'Whitefly', 'Thrips', 
                               'Caterpillar', 'Mealybug', 'Scale', 'Leafminer']
        
        # Build model architecture
        self.model = self._build_model()
        
        # Load weights
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            print(f"✅ Model loaded successfully from {model_path}")
            
            if 'val_acc' in checkpoint:
                print(f"   Validation accuracy: {checkpoint['val_acc']:.2f}%")
                
        except FileNotFoundError:
            print(f"❌ Model file not found at {model_path}")
            print("   Please train the model first: python train_pest_cnn.py")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            sys.exit(1)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _build_model(self):
        """Build the model architecture (must match training)"""
        num_classes = len(self.class_names)
        
        # Try to load model info
        try:
            with open('models/model_info.json', 'r') as f:
                model_info = json.load(f)
                model_name = model_info.get('model_name', 'resnet50')
        except:
            model_name = 'resnet50'
        
        print(f"   Using architecture: {model_name}")
        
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
        elif model_name == 'resnet18':
            model = models.resnet18(weights=None)
            in_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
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
            model = models.resnet50(weights=None)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        
        return model
    
    def predict(self, image_path, top_k=5):
        """Predict pest from image file"""
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            original_size = image.size
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            pest_name = self.class_names[predicted.item()]
            confidence_score = confidence.item() * 100
            
            # Get top-k predictions
            top_probs, top_indices = torch.topk(probabilities, min(top_k, len(self.class_names)))
            top_predictions = [(self.class_names[idx], prob.item() * 100) 
                              for idx, prob in zip(top_indices[0], top_probs[0])]
            
            # Get treatment recommendation
            treatment = self._get_treatment(pest_name)
            
            return {
                'success': True,
                'pest': pest_name,
                'confidence': round(confidence_score, 2),
                'treatment': treatment,
                'is_pest': True,
                'top_predictions': top_predictions,
                'image_size': original_size
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def predict_batch(self, image_paths):
        """Predict pests for multiple images"""
        results = []
        for path in image_paths:
            result = self.predict(path)
            results.append(result)
        return results
    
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


# ============================================
# COMMAND LINE INTERFACE
# ============================================

def main():
    parser = argparse.ArgumentParser(description='Pest Detection from Images')
    parser.add_argument('--image', '-i', type=str, help='Path to image file')
    parser.add_argument('--folder', '-f', type=str, help='Path to folder containing images')
    parser.add_argument('--top_k', '-k', type=int, default=5, help='Number of top predictions to show')
    parser.add_argument('--model', '-m', type=str, default='models/best_pest_model.pth', 
                       help='Path to model file')
    
    args = parser.parse_args()
    
    if not args.image and not args.folder:
        print("Usage examples:")
        print("  python predict_pest.py --image test_pest.jpg")
        print("  python predict_pest.py --folder test_images/")
        print("  python predict_pest.py -i test_pest.jpg -k 3")
        sys.exit(1)
    
    detector = PestDetector(model_path=args.model)
    
    if args.image:
        result = detector.predict(args.image, args.top_k)
        
        if result['success']:
            print("\n" + "=" * 60)
            print("🐛 PEST DETECTION RESULTS")
            print("=" * 60)
            print(f"📌 Primary Pest: {result['pest']}")
            print(f"📊 Confidence: {result['confidence']:.2f}%")
            print(f"\n💊 Treatment:")
            print(f"   {result['treatment']}")
            
            print(f"\n🏆 Top {len(result['top_predictions'])} Predictions:")
            for i, (pest, conf) in enumerate(result['top_predictions'], 1):
                print(f"   {i}. {pest}: {conf:.2f}%")
            print("=" * 60)
        else:
            print(f"❌ Error: {result['error']}")
    
    elif args.folder:
        import glob
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG']
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(args.folder, ext)))
        
        print(f"\n📁 Found {len(image_paths)} images in {args.folder}")
        
        for img_path in image_paths:
            result = detector.predict(img_path)
            if result['success']:
                print(f"\n📸 {os.path.basename(img_path)}: {result['pest']} ({result['confidence']:.1f}%)")
            else:
                print(f"\n❌ {os.path.basename(img_path)}: Error")


if __name__ == "__main__":
    main()