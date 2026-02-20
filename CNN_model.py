import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score, confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import time
from tqdm import tqdm
import pandas as pd
from torch.optim.lr_scheduler import ReduceLROnPlateau

# --- Configuration ---
class CONFIG:
    BATCH_SIZE = 32
    EPOCHS = 20
    INITIAL_LR = 0.001
    IMG_SIZE = 230
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), 'models')
    RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'results')
    MODEL_TYPE = "custom"  # Options: "custom", "resnet18", "efficientnet", "densenet" 
    DATA_DIR = os.path.join(os.path.dirname(__file__), 'preprocessed_data_split')
    EARLY_STOPPING_PATIENCE = 10

# Create directories
os.makedirs(CONFIG.MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(CONFIG.RESULTS_PATH, exist_ok=True)

print(f"Using device: {CONFIG.DEVICE}")
print(f"Selected model: {CONFIG.MODEL_TYPE}")

# --- Datasets ---
def load_datasets():
    try:
        train_dataset = datasets.ImageFolder(os.path.join(CONFIG.DATA_DIR, 'train'))
        val_dataset = datasets.ImageFolder(os.path.join(CONFIG.DATA_DIR, 'val'))
        test_dataset = datasets.ImageFolder(os.path.join(CONFIG.DATA_DIR, 'test'))
        
        train_loader = DataLoader(train_dataset, batch_size=CONFIG.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=CONFIG.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Validation dataset size: {len(val_dataset)}")
        print(f"Test dataset size: {len(test_dataset)}")
        print(f"Class mapping: {train_dataset.class_to_idx}")
        
        return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader
    except FileNotFoundError as e:
        print(f"Dataset directory not found: {e}")
        print("If running for inference only, dataset loading error can be ignored.")
        return None, None, None, None, None, None

# --- Custom CNN Model ---
class BrainTumorCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(BrainTumorCNN, self).__init__()
        
        # First block with residual connection
        self.conv1_1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.conv1_2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        
        # Second block with residual connection
        self.conv2_1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv2_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        
        # Third block with residual connection
        self.conv3_1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.conv3_2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        
        # Fourth block with residual connection and attention
        self.conv4_1 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.conv4_2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.pool4 = nn.MaxPool2d(kernel_size=2)
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 256, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Calculate feature map size
        feature_size = CONFIG.IMG_SIZE // (2**4)  #After 4 max-pooling operations
        
        # Classification head with a better dropout strategy
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * feature_size * feature_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5), 
            nn.Linear(512, 256), 
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x):
        # Block 1 with residual connection
        residual = self.conv1_1(x)
        x = self.conv1_2(residual)
        x = x + residual
        x = self.pool1(x)
        
        # Block 2 with residual connection
        residual = self.conv2_1(x)
        x = self.conv2_2(residual)
        x = x + residual
        x = self.pool2(x)
        
        # Block 3 with residual connection
        residual = self.conv3_1(x)
        x = self.conv3_2(residual)
        x = x + residual
        x = self.pool3(x)
        
        # Block 4 with residual connection and attention
        residual = self.conv4_1(x)
        x = self.conv4_2(residual)
        x = x + residual
        
        # Apply attention
        att = self.attention(x)
        x = x * att
        
        x = self.pool4(x)
        
        # Classification
        x = self.classifier(x)
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

# --- Model Selection ---
def get_model(model_type, num_classes=2):
    if model_type == "custom":
        return BrainTumorCNN(num_classes=num_classes)
    
    elif model_type == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Freeze early layers
        for param in list(model.parameters())[:-10]:
            param.requires_grad = False
        # Replace final layer
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    
    elif model_type == "efficientnet":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Freeze early layers
        for param in list(model.parameters())[:-15]:
            param.requires_grad = False
        # Replace classifier
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
        
    elif model_type == "densenet":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        # Freeze early layers
        for param in list(model.parameters())[:-10]:
            param.requires_grad = False
        # Replace classifier
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

# --- Training Utils ---
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Store predictions and labels for metrics
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / total
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels

# --- Training Loop ---
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device):
    best_val_f1 = 0.0
    epochs_no_improve = 0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'lr': []
    }
    
    start_time = time.time()
    
    for epoch in range(CONFIG.EPOCHS):
        # Training
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validation
        val_loss, val_acc, val_f1, _, _ = validate(
            model, val_loader, criterion, device
        )
        
        # Scheduler step
        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)
        
        # Log progress
        print(f"Epoch {epoch+1}/{CONFIG.EPOCHS} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, "
              f"LR: {current_lr:.6f}")
        
        # Check if we should save the model (best validation F1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
            }, os.path.join(CONFIG.MODEL_SAVE_PATH, f'model_best_{CONFIG.MODEL_TYPE}.pth'))
            print(f"Saved new best model with F1: {val_f1:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        # Early stopping
        if epochs_no_improve >= CONFIG.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping triggered after {epoch+1} epochs!")
            break
    
    total_time = time.time() - start_time
    print(f"Training completed in {total_time/60:.2f} minutes")
    
    # Save  final model
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_f1': val_f1,
        'val_acc': val_acc,
    }, os.path.join(CONFIG.MODEL_SAVE_PATH, f'model_final_{CONFIG.MODEL_TYPE}.pth'))
    
    # Save trainning history
    pd.DataFrame(history).to_csv(os.path.join(CONFIG.RESULTS_PATH, f'training_history_{CONFIG.MODEL_TYPE}.csv'), index=False)
    
    return history

# --- Evaluation and Visualisation ---
def plot_training_history(history):
    plt.figure(figsize=(18, 10))
    
    # Plot loss
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    
    # Plot accuracy
    plt.subplot(2, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Over Epochs')
    plt.legend()
    plt.grid(True)
    
    # Plot F1 score
    plt.subplot(2, 2, 3)
    plt.plot(history['val_f1'], label='Validation F1 Score')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.title('F1 Score Over Epochs')
    plt.legend()
    plt.grid(True)
    
    # Plot learning rate
    plt.subplot(2, 2, 4)
    plt.plot(history['lr'], label='Learning Rate')
    plt.xlabel('Epochs')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Over Epochs')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG.RESULTS_PATH, f'training_history_{CONFIG.MODEL_TYPE}.png'))
    plt.close()

# plot matrix to identify number of false positives and negatives
def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG.RESULTS_PATH, f'confusion_matrix_{CONFIG.MODEL_TYPE}.png'))
    plt.close()

# Graph to show false positve/negative 
def plot_roc_curve(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG.RESULTS_PATH, f'roc_curve_{CONFIG.MODEL_TYPE}.png'))
    plt.close()

def visualize_model_predictions(model, loader, device, num_images=8):
    model.eval()
    images_so_far = 0
    fig = plt.figure(figsize=(15, 12))
    
    class_names = loader.dataset.classes
    
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            for j in range(inputs.size()[0]):
                images_so_far += 1
                ax = plt.subplot(num_images//2, 4, images_so_far)
                ax.axis('off')
                
                # Unnormalize images for visualization
                img = inputs.cpu().data[j].numpy().transpose((1, 2, 0))
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = std * img + mean
                img = np.clip(img, 0, 1)
                
                ax.imshow(img)
                
                # Red for wrong predictions, green for correct ones
                color = 'green' if preds[j] == labels[j] else 'red'
                title = f'pred: {class_names[preds[j]]}\ntrue: {class_names[labels[j]]}'
                ax.set_title(title, color=color)
                
                if images_so_far == num_images:
                    plt.tight_layout()
                    plt.savefig(os.path.join(CONFIG.RESULTS_PATH, f'predictions_visualized_{CONFIG.MODEL_TYPE}.png'))
                    plt.close()
                    return
        
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG.RESULTS_PATH, f'predictions_visualized_{CONFIG.MODEL_TYPE}.png'))
        plt.close()

def evaluate_model(model, test_loader, criterion, device):
    # Evaluate on test set
    test_loss, test_acc, test_f1, test_preds, test_labels = validate(
        model, test_loader, criterion, device
    )
    
    # Get class probabilities for ROC curve
    model.eval()
    probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs.extend(torch.nn.functional.softmax(outputs, dim=1)[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Print results
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")
    
    # Print classification report
    report = classification_report(test_labels, test_preds, target_names=test_loader.dataset.classes)
    print(f"Classification Report:\n{report}")
    
    # Save classification report to file
    with open(os.path.join(CONFIG.RESULTS_PATH, f'classification_report_{CONFIG.MODEL_TYPE}.txt'), 'w') as f:
        f.write(report)
    
    # Plot confusion matrix
    plot_confusion_matrix(test_labels, test_preds, test_loader.dataset.classes)
    
    # Plot ROC curve
    plot_roc_curve(all_labels, probs)
    
    # Visualize predictions
    visualize_model_predictions(model, test_loader, device)
    
    # Return metrics
    return test_acc, test_f1

# --- Main Execution ---
if __name__ == "__main__":
    # Load datasets
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = load_datasets()
    
    # Initialize model
    model = get_model(CONFIG.MODEL_TYPE).to(CONFIG.DEVICE)
    print(f"Model initialized: {CONFIG.MODEL_TYPE}")
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG.INITIAL_LR)
    
    # ReduceLROnPlateau 
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    # Train the model
    if train_loader is not None and val_loader is not None:
        history = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, CONFIG.DEVICE)
        
        # Plot training history
        plot_training_history(history)
        
        # Evaluate on test set
        if test_loader is not None:
            test_acc, test_f1 = evaluate_model(model, test_loader, criterion, CONFIG.DEVICE)
            
            # Print final results
            print(f"Final Test Results for {CONFIG.MODEL_TYPE}:")
            print(f"Test Accuracy: {test_acc:.4f}")
            print(f"Test F1 Score: {test_f1:.4f}")
    else:
        print("Skipping training phase - no datasets available")