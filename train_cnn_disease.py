import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import os
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import json
import time

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"PyTorch version: {torch.__version__}")

# ============================================
# CONFIGURATION
# ============================================

DATA_DIR = r"D:\FYP\dataset\Pest-disease detection dataset"  # Change this to your dataset path
BATCH_SIZE = 32
EPOCHS = 15  # Start with 15, can increase
LEARNING_RATE = 0.001
NUM_WORKERS = 0  # Changed to 0 to avoid multiprocessing RuntimeError on Windows
IMG_SIZE = 224

# ============================================
# DATA PREPARATION
# ============================================

print("\n📁 Setting up data loaders...")

# Data augmentation for training (helps prevent overfitting)
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# Validation transforms (no augmentation)
val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# Load the dataset
try:
    # Assume dataset is organized as:
    # plantvillage/
    #   train/
    #     class1/
    #     class2/
    #   val/
    #     class1/
    #     class2/
    
    train_dir = os.path.join(DATA_DIR, 'train')
    val_dir = os.path.join(DATA_DIR, 'val')
    
    if os.path.exists(train_dir) and os.path.exists(val_dir):
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
    else:
        # If not pre-split, split the main dataset
        print("No train/val folders found. Splitting main dataset...")
        full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)
        
        # Split 80% train, 20% validation
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Apply different transforms to validation
        val_dataset.dataset.transform = val_transforms
    
    # Get class names
    if hasattr(train_dataset, 'classes'):
        class_names = train_dataset.classes
    else:
        class_names = train_dataset.dataset.classes
    
    print(f"✅ Found {len(class_names)} classes")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                              shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                            shuffle=False, num_workers=NUM_WORKERS)
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    print("\n📌 Please ensure your dataset is in the correct folder structure:")
    print("   plantvillage/")
    print("     ├── train/")
    print("     │   ├── Apple___Apple_scab/")
    print("     │   ├── Apple___Black_rot/")
    print("     │   └── ...")
    print("     └── val/")
    print("         ├── Apple___Apple_scab/")
    print("         └── ...")
    exit()

# ============================================
# BUILD THE MODEL
# ============================================

print("\n🏗️ Building model...")

# Load pre-trained ResNet50
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

# Freeze early layers (they already know basic features)
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer for our specific classes
num_classes = len(class_names)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, num_classes)
)

# Move model to GPU if available
model = model.to(device)

print(f"✅ Model created with {num_classes} output classes")
print(f"   Trainable parameters: {sum(p.requires_grad for p in model.parameters())}")

# ============================================
# LOSS FUNCTION AND OPTIMIZER
# ============================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

# ============================================
# TRAINING FUNCTION
# ============================================

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc

def validate_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc

# ============================================
# TRAINING LOOP
# ============================================

print("\n🚀 Starting training...")
print("=" * 50)

best_val_acc = 0
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': []
}

start_time = time.time()

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("-" * 30)
    
    # Train
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    
    # Validate
    val_loss, val_acc = validate_epoch(model, val_loader, criterion)
    
    # Update learning rate
    scheduler.step(val_loss)
    
    # Store history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'class_names': class_names
        }, 'best_disease_model.pth')
        print(f"✅ Saved best model (Val Acc: {val_acc:.2f}%)")

# ============================================
# TRAINING COMPLETE
# ============================================

training_time = time.time() - start_time
print("\n" + "=" * 50)
print("🎉 TRAINING COMPLETE!")
print("=" * 50)
print(f"📊 Best Validation Accuracy: {best_val_acc:.2f}%")
print(f"⏱️ Total Training Time: {training_time/60:.2f} minutes")
print(f"💾 Model saved as: best_disease_model.pth")

# ============================================
# SAVE CLASS NAMES
# ============================================

with open('class_names.json', 'w') as f:
    json.dump(class_names, f)
print("✅ Class names saved to class_names.json")

# ============================================
# PLOT TRAINING HISTORY
# ============================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Loss plot
ax1.plot(history['train_loss'], label='Train Loss', marker='o')
ax1.plot(history['val_loss'], label='Val Loss', marker='o')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Validation Loss')
ax1.legend()
ax1.grid(True)

# Accuracy plot
ax2.plot(history['train_acc'], label='Train Accuracy', marker='o')
ax2.plot(history['val_acc'], label='Val Accuracy', marker='o')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training and Validation Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

print("✅ Training history plot saved as training_history.png")

# ============================================
# SAMPLE PREDICTION TEST
# ============================================

def test_prediction(image_path):
    """Test the model on a single image"""
    from PIL import Image
    
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    disease = class_names[predicted.item()]
    confidence_score = confidence.item() * 100
    
    return disease, confidence_score

print("\n📌 To test a prediction, run:")
print("   from train_cnn_disease import test_prediction")
print("   disease, confidence = test_prediction('path/to/leaf_image.jpg')")
print("   print(f'Disease: {disease}, Confidence: {confidence:.2f}%')")