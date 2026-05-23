import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import shutil
from tqdm import tqdm
import cv2
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image

# ============================================================================
# STEP 1: DATASET ORGANIZATION (3 CLASSES)
# ============================================================================

class DatasetOrganizer:
    """Organizes the two datasets into a unified structure with 3 target classes"""
    
    def __init__(self, source_a_path, source_b_path, master_path):
        """
        Args:
            source_a_path: Path to Stroke CT dataset (with Bleeding, Ischemia, Normal)
            source_b_path: Path to Tumor MRI dataset (with Glioma, Meningioma, Pituitary, notumor)
            master_path: Path where unified dataset will be created
        """
        self.source_a = Path(source_a_path)
        self.source_b = Path(source_b_path)
        self.master = Path(master_path)
        
        # Mapping from source folders to target classes (3 CLASSES ONLY)
        self.mapping = {
            'Hemorrhagic': ['Bleeding'],  # From Source A
            'Ischemic': ['Ischemia'],     # From Source A
            'Tumor': ['Glioma', 'Meningioma', 'Pituitary']  # From Source B
            # NOTE: 'Normal' and 'notumor' are EXCLUDED as per project requirements
        }
    
    def organize(self):
        """Creates the unified master dataset structure"""
        print("=" * 70)
        print("STEP 1: ORGANIZING DATASETS (3 CLASSES)")
        print("=" * 70)
        
        # Create master directory
        self.master.mkdir(parents=True, exist_ok=True)
        
        # Create target class folders
        for target_class in self.mapping.keys():
            (self.master / target_class).mkdir(exist_ok=True)
        
        # Copy files with progress tracking
        for target_class, source_folders in self.mapping.items():
            print(f"\n📁 Processing {target_class} class...")
            
            for source_folder in source_folders:
                # Check in Source A (CT)
                source_path_a = self.source_a / source_folder
                if source_path_a.exists():
                    self._copy_images(source_path_a, self.master / target_class, source_folder)
                
                # Check in Source B (MRI)
                source_path_b = self.source_b / source_folder
                if source_path_b.exists():
                    self._copy_images(source_path_b, self.master / target_class, source_folder)
        
        # Print summary
        self.print_summary()
    
    def _copy_images(self, source, destination, folder_name):
        """Copies images from source to destination"""
        images = list(source.glob('*.jpg')) + list(source.glob('*.png')) + list(source.glob('*.jpeg'))
        
        for img_path in tqdm(images, desc=f"  Copying from {folder_name}"):
            # Create unique filename to avoid overwriting
            new_name = f"{folder_name}_{img_path.name}"
            shutil.copy2(img_path, destination / new_name)
    
    def print_summary(self):
        """Prints dataset statistics"""
        print("\n" + "=" * 70)
        print("DATASET SUMMARY (3 CLASSES)")
        print("=" * 70)
        
        total = 0
        for class_name in self.mapping.keys():
            class_path = self.master / class_name
            count = len(list(class_path.glob('*.jpg')) + list(class_path.glob('*.png')) + list(class_path.glob('*.jpeg')))
            print(f"{class_name:15s}: {count:6d} images")
            total += count
        
        print("-" * 70)
        print(f"{'TOTAL':15s}: {total:6d} images")
        print("=" * 70)


# ============================================================================
# STEP 2: CUSTOM DATASET CLASS
# ============================================================================

class BrainScanDataset(Dataset):
    """Custom PyTorch Dataset for brain scans"""
    
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels (0-2)
            transform: Data augmentation transforms
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


# ============================================================================
# STEP 3: DATA PREPARATION WITH CLASS BALANCING
# ============================================================================

class DataPreparator:
    """Prepares data with proper splitting and class weight calculation"""
    
    def __init__(self, master_path, img_size=224, batch_size=32):
        self.master_path = Path(master_path)
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = ['Hemorrhagic', 'Ischemic', 'Tumor']  # 3 CLASSES
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
    
    def prepare(self):
        """Prepares train and validation dataloaders"""
        print("\n" + "=" * 70)
        print("STEP 2: PREPARING DATA")
        print("=" * 70)
        
        # Collect all image paths and labels
        all_paths = []
        all_labels = []
        
        for class_name in self.class_names:
            class_folder = self.master_path / class_name
            images = list(class_folder.glob('*.jpg')) + list(class_folder.glob('*.png')) + list(class_folder.glob('*.jpeg'))
            
            all_paths.extend([str(p) for p in images])
            all_labels.extend([self.class_to_idx[class_name]] * len(images))
        
        print(f"\n✅ Total images collected: {len(all_paths)}")
        print(f"   Class distribution:")
        for class_name in self.class_names:
            count = all_labels.count(self.class_to_idx[class_name])
            print(f"   - {class_name}: {count} images ({100*count/len(all_labels):.1f}%)")
        
        # Stratified split (80% train, 20% validation)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            all_paths, all_labels, test_size=0.2, stratify=all_labels, random_state=42
        )
        
        print(f"\n✅ Training set: {len(train_paths)} images")
        print(f"✅ Validation set: {len(val_paths)} images")
        
        # Calculate class weights for imbalanced data
        self.class_weights = self._calculate_class_weights(train_labels)
        print("\n📊 Class Weights (for handling imbalance):")
        for name, weight in zip(self.class_names, self.class_weights):
            print(f"  {name:15s}: {weight:.4f}")
        
        # Define transforms
        train_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Create datasets
        train_dataset = BrainScanDataset(train_paths, train_labels, train_transform)
        val_dataset = BrainScanDataset(val_paths, val_labels, val_transform)
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2)
        
        return train_loader, val_loader
    
    def _calculate_class_weights(self, labels):
        """Calculates weights for each class based on frequency"""
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        weights = total / (len(unique) * counts)
        return torch.FloatTensor(weights)


# ============================================================================
# STEP 4: MODEL ARCHITECTURE
# ============================================================================

class BrainClassifier(nn.Module):
    """ResNet18-based classifier for brain scans (3 classes)"""
    
    def __init__(self, num_classes=3, pretrained=True):
        super(BrainClassifier, self).__init__()
        
        # Load ImageNet-pretrained ResNet18 when requested.
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet18(weights=weights)
        
        # Modify final layer for our 3 classes
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.resnet(x)


# ============================================================================
# STEP 5: TRAINING PIPELINE
# ============================================================================

class Trainer:
    """Handles model training and validation"""
    
    def __init__(self, model, train_loader, val_loader, class_weights, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss function with class weights
        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5
        )
        
        # History tracking
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
    
    def train_epoch(self):
        """Trains for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in tqdm(self.train_loader, desc="Training"):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validates the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validating"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs=20):
        """Main training loop"""
        print("\n" + "=" * 70)
        print("STEP 3: TRAINING MODEL")
        print("=" * 70)
        
        best_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            self.scheduler.step(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), 'best_brain_classifier.pth')
                print(f"✅ Best model saved! (Accuracy: {best_acc:.2f}%)")
        
        print("\n" + "=" * 70)
        print(f"Training Complete! Best Validation Accuracy: {best_acc:.2f}%")
        print("=" * 70)
        
        return self.history
    
    def plot_training_history(self):
        """Plots training and validation curves"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        axes[0].plot(self.history['train_loss'], label='Train Loss', linewidth=2)
        axes[0].plot(self.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[1].plot(self.history['train_acc'], label='Train Accuracy', linewidth=2)
        axes[1].plot(self.history['val_acc'], label='Val Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("\n✅ Training history saved as 'training_history.png'")
        plt.show()


# ============================================================================
# STEP 6: GRAD-CAM VISUALIZATION
# ============================================================================

class GradCAM:
    """Generates Grad-CAM heatmaps for explainability"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, image, class_idx):
        """
        Generates Grad-CAM heatmap
        
        Args:
            image: Input image tensor (1, 3, H, W)
            class_idx: Target class index
        
        Returns:
            heatmap: Numpy array of the heatmap
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(image)
        
        # Backward pass for target class
        self.model.zero_grad()
        output[0, class_idx].backward()
        
        # Generate CAM
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)
        
        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


# ============================================================================
# STEP 7: EVALUATION AND VISUALIZATION
# ============================================================================

class Evaluator:
    """Evaluates model and creates visualizations"""
    
    def __init__(self, model, val_loader, class_names, device='cuda'):
        self.model = model.to(device)
        self.val_loader = val_loader
        self.class_names = class_names
        self.device = device
    
    def evaluate(self):
        """Generates comprehensive evaluation metrics"""
        print("\n" + "=" * 70)
        print("STEP 4: EVALUATION")
        print("=" * 70)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Evaluating"):
                images = images.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        # Classification Report
        report = classification_report(all_labels, all_preds, 
                                       target_names=self.class_names, 
                                       digits=4)
        
        print("\n📊 Classification Report:")
        print(report)
        
        # Calculate per-class metrics
        print("\n📊 Per-Class Metrics:")
        for i, class_name in enumerate(self.class_names):
            class_mask = np.array(all_labels) == i
            class_preds = np.array(all_preds)[class_mask]
            class_labels = np.array(all_labels)[class_mask]
            
            if len(class_labels) > 0:
                accuracy = 100 * (class_preds == class_labels).sum() / len(class_labels)
                print(f"  {class_name:15s}: {accuracy:.2f}% accuracy")
        
        # Plot confusion matrix
        self.plot_confusion_matrix(cm)
        
        return cm, report
    
    def plot_confusion_matrix(self, cm):
        """Plots confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("\n✅ Confusion matrix saved as 'confusion_matrix.png'")
        plt.show()
    
    def visualize_gradcam(self, num_samples=6):
        """Creates Grad-CAM visualizations"""
        print("\n" + "=" * 70)
        print("STEP 5: GENERATING GRAD-CAM VISUALIZATIONS")
        print("=" * 70)
        
        # Get target layer for Grad-CAM (last conv layer of ResNet18)
        target_layer = self.model.resnet.layer4[-1].conv2
        gradcam = GradCAM(self.model, target_layer)
        
        # Get random samples
        dataiter = iter(self.val_loader)
        images, labels = next(dataiter)
        
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
        
        for i in range(min(num_samples, len(images))):
            image = images[i:i+1].to(self.device)
            true_label = labels[i].item()
            
            # Get prediction
            with torch.no_grad():
                output = self.model(image)
                _, pred_label = torch.max(output, 1)
                pred_label = pred_label.item()
            
            # Generate Grad-CAM
            cam = gradcam.generate(image, pred_label)
            
            # Prepare original image
            img_np = images[i].permute(1, 2, 0).numpy()
            img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img_np = np.clip(img_np, 0, 1)
            
            # Resize CAM to match image size
            cam_resized = cv2.resize(cam, (224, 224))
            
            # Create heatmap
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
            
            # Overlay
            overlay = 0.6 * img_np + 0.4 * heatmap
            
            # Determine if prediction is correct
            is_correct = "✓" if pred_label == true_label else "✗"
            
            # Plot
            axes[i, 0].imshow(img_np)
            axes[i, 0].set_title(f'Original\nTrue: {self.class_names[true_label]}', fontsize=10)
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(cam_resized, cmap='jet')
            axes[i, 1].set_title('Grad-CAM Heatmap', fontsize=10)
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title(f'Overlay {is_correct}\nPred: {self.class_names[pred_label]}', fontsize=10)
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig('gradcam_visualizations.png', dpi=300, bbox_inches='tight')
        print("\n✅ Grad-CAM visualizations saved as 'gradcam_visualizations.png'")
        plt.show()


# ============================================================================
# MAIN EXECUTION PIPELINE
# ============================================================================

def main(source_a_path=None, source_b_path=None, master_path="Master_Dataset", num_epochs=20, organize=False):
    """
    Complete pipeline execution
    
    Args:
        source_a_path: Path to CT Stroke dataset
        source_b_path: Path to MRI Tumor dataset
        master_path: Path for unified dataset
        num_epochs: Number of training epochs
    """
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Using device: {device}")
    if device == 'cpu':
        print("⚠️  WARNING: Training on CPU will be VERY slow. GPU recommended.")
    
    # Step 1: Organize datasets when raw source paths are provided.
    if organize:
        if not source_a_path or not source_b_path:
            raise ValueError("--source-a and --source-b are required when --organize is set.")
        organizer = DatasetOrganizer(source_a_path, source_b_path, master_path)
        organizer.organize()
    
    # Step 2: Prepare data
    preparator = DataPreparator(master_path, img_size=224, batch_size=32)
    train_loader, val_loader = preparator.prepare()
    
    # Step 3: Create model
    model = BrainClassifier(num_classes=3, pretrained=True)
    print(f"\n✅ Model created: ResNet18 with 3 output classes")
    
    # Step 4: Train model
    trainer = Trainer(model, train_loader, val_loader, preparator.class_weights, device)
    history = trainer.train(num_epochs=num_epochs)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Step 5: Load best model for evaluation
    model.load_state_dict(torch.load('best_brain_classifier.pth'))
    print("\n✅ Best model loaded for evaluation")
    
    # Step 6: Evaluate
    evaluator = Evaluator(model, val_loader, preparator.class_names, device)
    cm, report = evaluator.evaluate()
    
    # Step 7: Visualize Grad-CAM
    evaluator.visualize_gradcam(num_samples=6)
    
    print("\n" + "=" * 70)
    print("🎉 PROJECT COMPLETE! 🎉")
    print("=" * 70)
    print("\nGenerated files:")
    print("  📁 best_brain_classifier.pth - Trained model weights")
    print("  📊 training_history.png - Training curves")
    print("  📊 confusion_matrix.png - Performance visualization")
    print("  🔥 gradcam_visualizations.png - Explainability heatmaps")
    print("=" * 70)


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the brain CT/MRI classifier.")
    parser.add_argument("--master", default="Master_Dataset", help="Path to the organized dataset.")
    parser.add_argument("--source-a", default=None, help="Optional raw stroke CT dataset path.")
    parser.add_argument("--source-b", default=None, help="Optional raw tumor MRI dataset path.")
    parser.add_argument("--organize", action="store_true", help="Organize raw datasets before training.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    args = parser.parse_args()

    main(
        source_a_path=args.source_a,
        source_b_path=args.source_b,
        master_path=args.master,
        num_epochs=args.epochs,
        organize=args.organize,
    )
