import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import json
from tqdm import tqdm

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================
# STEP 1: Data Preparation & Augmentation
# ============================================

# Data transformations for training (with augmentation)
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# Data transformations for validation/testing (no augmentation)
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# Load dataset (PlantVillage folder structure)
# Folder structure should be:
# plantvillage/
#   train/
#     class1/
#     class2/
#   val/
#     class1/
#     class2/

def load_data(data_dir, batch_size=32):
    """Load dataset from directory structure"""
    
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    # Load datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
    
    # Get class names
    class_names = train_dataset.classes
    print(f"Found {len(class_names)} classes: {class_names}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader, class_names


# ============================================
# STEP 2: Model Architecture (ResNet50 with Transfer Learning)
# ============================================

class PlantDiseaseClassifier(nn.Module):
    def __init__(self, num_classes, model_name='resnet50'):
        super(PlantDiseaseClassifier, self).__init__()
        
        if model_name == 'resnet50':
            # Load pre-trained ResNet50
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            in_features = self.backbone.fc.in_features
            # Replace the final fully connected layer
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        elif model_name == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        else:
            raise ValueError("model_name must be 'resnet50' or 'resnet18'")
    
    def forward(self, x):
        return self.backbone(x)


# ============================================
# STEP 3: Training Function
# ============================================

def train_model(model, train_loader, val_loader, epochs=20, lr=0.001):
    """Train the model"""
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 30)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in tqdm(train_loader, desc="Training"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Store history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_disease_model.pth')
            print(f"✅ Saved best model with validation accuracy: {val_acc:.2f}%")
    
    return model, history


# ============================================
# STEP 4: Prediction Function
# ============================================

def predict_disease(model, image_path, class_names, device):
    """Predict disease from an image"""
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    disease_name = class_names[predicted.item()]
    confidence_score = confidence.item() * 100
    
    # Get top-3 predictions
    top3_probs, top3_indices = torch.topk(probabilities, 3)
    top3_predictions = [(class_names[idx], prob.item() * 100) 
                        for idx, prob in zip(top3_indices[0], top3_probs[0])]
    
    return {
        'disease': disease_name,
        'confidence': confidence_score,
        'top3_predictions': top3_predictions,
        'is_healthy': 'healthy' in disease_name.lower()
    }


# ============================================
# STEP 5: Visualization Functions
# ============================================

def plot_training_history(history):
    """Plot training and validation curves"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    
    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()


# ============================================
# STEP 6: Grad-CAM Visualization (Model Interpretability)
# ============================================

class GradCAM:
    """Gradient-weighted Class Activation Mapping for model interpretability"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def generate_heatmap(self, input_tensor, class_idx=None):
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0][class_idx] = 1
        output.backward(gradient=one_hot)
        
        # Pool gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight activations
        for i in range(pooled_gradients.size(0)):
            self.activations[0, i, :, :] *= pooled_gradients[i]
        
        # Generate heatmap
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = torch.relu(heatmap)
        heatmap = heatmap / torch.max(heatmap)
        
        return heatmap.cpu().detach().numpy()


# ============================================
# STEP 7: Main Execution
# ============================================

if __name__ == "__main__":
    
    # Configuration
    DATA_DIR = "plantvillage"  # Path to your dataset
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 0.001
    
    # Load data
    print("=" * 50)
    print("PLANT DISEASE DETECTION SYSTEM")
    print("=" * 50)
    
    # If you have the dataset, uncomment these lines:
    # train_loader, val_loader, class_names = load_data(DATA_DIR, BATCH_SIZE)
    # num_classes = len(class_names)
    # 
    # # Create model
    # model = PlantDiseaseClassifier(num_classes=num_classes, model_name='resnet50')
    # model = model.to(device)
    # 
    # # Train model
    # model, history = train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE)
    # 
    # # Plot training history
    # plot_training_history(history)
    
    # For demonstration, let's show how to use a pre-trained model
    print("\n📁 To train the model, you need:")
    print("   1. Download PlantVillage dataset from Kaggle")
    print("   2. Organize it into train/val folders")
    print("   3. Update DATA_DIR path")
    print("\nOr use a pre-trained model for inference:")
    
    # Example: Load a pre-trained model for inference
    # model = PlantDiseaseClassifier(num_classes=38, model_name='resnet18')
    # model.load_state_dict(torch.load('best_disease_model.pth', map_location=device))
    # model = model.to(device)
    # 
    # # Predict on a new image
    # result = predict_disease(model, 'test_leaf.jpg', class_names, device)
    # print(f"\n🌿 Prediction: {result['disease']}")
    # print(f"📊 Confidence: {result['confidence']:.2f}%")
    # print(f"🏆 Top 3: {result['top3_predictions']}")
    
    print("\n✅ Disease detection module ready!")
    print("   Run with actual data to train and test the model.")