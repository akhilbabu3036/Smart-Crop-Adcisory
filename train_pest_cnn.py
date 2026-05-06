"""
Complete Pest Detection CNN Training Script
Supports multiple architectures, data augmentation, and checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import os
import json
import time
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Set random seeds for reproducibility
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ============================================
# CONFIGURATION
# ============================================

class Config:
    # Paths
    DATA_DIR = "D:\FYP\dataset\pest dataset"
    MODEL_SAVE_PATH = "models/best_pest_model.pth"
    CHECKPOINT_PATH = "models/checkpoint.pth"
    
    # Training parameters
    BATCH_SIZE = 8
    EPOCHS = 15
    LEARNING_RATE = 0.001
    NUM_WORKERS = 4
    
    # Model parameters
    IMG_SIZE = 224
    MODEL_NAME = "efficientnet_b3"  # Options: resnet50, resnet18, efficientnet_b3, mobilenet_v2
    USE_PRETRAINED = True
    FREEZE_BACKBONE = False  # Set True for faster training, False for better accuracy
    
    # Data augmentation
    USE_AUGMENTATION = True
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 7
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"🚀 Using device: {Config.DEVICE}")
print(f"📁 Data directory: {Config.DATA_DIR}")

# ============================================
# DATA TRANSFORMS
# ============================================

def get_transforms(img_size=224, use_augmentation=True):
    """Get data transformations for training and validation"""
    
    # Training transforms (with augmentation)
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(30),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    # Validation transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

# ============================================
# LOAD DATASET
# ============================================

def load_datasets(data_dir, img_size=224, use_augmentation=True):
    """Load train and validation datasets"""
    
    train_transform, val_transform = get_transforms(img_size, use_augmentation)
    
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    # Check if pre-split directories exist
    if os.path.exists(train_dir) and os.path.exists(val_dir):
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        class_names = train_dataset.classes
    else:
        # Use full dataset and split
        full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
        class_names = full_dataset.classes
        
        # Split 80/20
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Apply validation transforms
        val_dataset.dataset.transform = val_transform
    
    return train_dataset, val_dataset, class_names

# ============================================
# BUILD MODEL
# ============================================

def build_model(num_classes, model_name='resnet50', use_pretrained=True, freeze_backbone=False):
    """Build the CNN model with transfer learning"""
    
    print(f"🏗️ Building model: {model_name}")
    
    if model_name == 'resnet50':
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if use_pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    elif model_name == 'efficientnet_b3':
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1 if use_pretrained else None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if use_pretrained else None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    # Freeze backbone if specified
    if freeze_backbone:
        print("   Freezing backbone layers...")
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze the final classifier
        if model_name in ['resnet50', 'resnet18']:
            for param in model.fc.parameters():
                param.requires_grad = True
        elif model_name == 'efficientnet_b3':
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif model_name == 'mobilenet_v2':
            for param in model.classifier.parameters():
                param.requires_grad = True
    
    return model

# ============================================
# TRAINING FUNCTIONS
# ============================================

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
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
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/len(train_loader):.4f}',
            'acc': f'{100*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({
                'loss': f'{running_loss/len(val_loader):.4f}',
                'acc': f'{100*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc, all_preds, all_labels

# ============================================
# SAVE CHECKPOINT
# ============================================

def save_checkpoint(model, optimizer, epoch, val_acc, class_names, filepath):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'class_names': class_names
    }
    torch.save(checkpoint, filepath)
    print(f"💾 Checkpoint saved to {filepath}")

def load_checkpoint(model, optimizer, filepath):
    """Load training checkpoint"""
    checkpoint = torch.load(filepath, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    val_acc = checkpoint['val_acc']
    class_names = checkpoint['class_names']
    print(f"📂 Checkpoint loaded from {filepath} (Epoch {epoch}, Val Acc: {val_acc:.2f}%)")
    return model, optimizer, epoch, val_acc, class_names

# ============================================
# PLOT FUNCTIONS
# ============================================

def plot_training_history(history):
    """Plot training and validation curves"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', marker='s', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    print("📊 Training history saved to training_history.png")

def plot_confusion_matrix(labels, preds, class_names):
    """Plot confusion matrix"""
    cm = confusion_matrix(labels, preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
    print("📊 Confusion matrix saved to confusion_matrix.png")

# ============================================
# MAIN TRAINING FUNCTION
# ============================================

def main():
    print("=" * 60)
    print("🐛 PEST DETECTION CNN TRAINING")
    print("=" * 60)
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Load datasets
    print("\n📁 Loading datasets...")
    train_dataset, val_dataset, class_names = load_datasets(
        Config.DATA_DIR, 
        Config.IMG_SIZE, 
        Config.USE_AUGMENTATION
    )
    
    print(f"✅ Found {len(class_names)} pest classes:")
    for i, name in enumerate(class_names):
        print(f"   {i+1}. {name}")
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=Config.NUM_WORKERS
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=Config.NUM_WORKERS
    )
    
    # Build model
    print("\n🏗️ Building model...")
    model = build_model(
        len(class_names),
        Config.MODEL_NAME,
        Config.USE_PRETRAINED,
        Config.FREEZE_BACKBONE
    )
    model = model.to(Config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5, verbose=True
    )
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0
    patience_counter = 0
    start_time = time.time()
    
    # Training loop
    print("\n🚀 Starting training...")
    print("=" * 60)
    
    for epoch in range(Config.EPOCHS):
        print(f"\n📌 Epoch {epoch+1}/{Config.EPOCHS}")
        print("-" * 40)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE
        )
        
        # Validate
        val_loss, val_acc, val_preds, val_labels = validate(
            model, val_loader, criterion, Config.DEVICE
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print results
        print(f"\n📊 Results:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"   Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': class_names,
                'val_acc': val_acc,
                'model_name': Config.MODEL_NAME
            }, Config.MODEL_SAVE_PATH)
            print(f"   ✅ Saved best model (Val Acc: {val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            save_checkpoint(model, optimizer, epoch, val_acc, class_names, Config.CHECKPOINT_PATH)
        
        # Early stopping
        if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
            print(f"\n⏹️ Early stopping triggered after {Config.EARLY_STOPPING_PATIENCE} epochs without improvement")
            break
    
    # Training complete
    training_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print(f"📊 Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"⏱️ Total Training Time: {training_time/60:.2f} minutes")
    print(f"💾 Model saved to: {Config.MODEL_SAVE_PATH}")
    
    # Save class names
    with open('models/pest_class_names.json', 'w') as f:
        json.dump(class_names, f)
    print("📋 Class names saved to models/pest_class_names.json")
    
    # Plot training history
    plot_training_history(history)
    
    # Generate classification report
    print("\n📋 Classification Report:")
    print(classification_report(val_labels, val_preds, target_names=class_names))
    
    # Plot confusion matrix
    plot_confusion_matrix(val_labels, val_preds, class_names)
    
    # Save final model info
    model_info = {
        'model_name': Config.MODEL_NAME,
        'num_classes': len(class_names),
        'img_size': Config.IMG_SIZE,
        'best_accuracy': best_val_acc,
        'total_epochs': epoch + 1,
        'training_time_minutes': round(training_time / 60, 2),
        'trainable_params': trainable_params,
        'total_params': total_params
    }
    
    with open('models/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("\n✅ Training complete! Model ready for inference.")
    print("📌 To test the model: python predict_pest.py --image test_image.jpg")

if __name__ == "__main__":
    main()