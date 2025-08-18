#!/usr/bin/env python3
"""
Sketch-a-Net Model Implementation for Rey-Osterrieth Complex Figure Test

This module implements the Sketch-a-Net neural network architecture specifically
adapted for analyzing Rey-Osterrieth Complex Figure Test drawings.

Key components:
- Sketch-a-Net CNN architecture for hand-drawn figure analysis
- Custom dataset class for ROCFT images
- Training utilities with early stopping and validation
- Model persistence and loading functionality
- Comprehensive training metrics and logging

Authors: Research Team
Date: August 2025
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr

# Add the script directory to Python path
sys.path.append(str(Path(__file__).parent))

class SketchANet(nn.Module):
    """
    Sketch-a-Net architecture adapted for Rey-Osterrieth Complex Figure Test scoring.
    
    This architecture is specifically designed for analyzing hand-drawn sketches
    and extracting relevant features for neuropsychological assessment.
    """
    
    def __init__(self, num_classes: int = 1, dropout_rate: float = 0.5, 
                 input_channels: int = 3):
        """
        Initialize Sketch-a-Net model.
        
        Args:
            num_classes: Number of output classes (1 for regression)
            dropout_rate: Dropout probability
            input_channels: Number of input channels (3 for RGB)
        """
        super(SketchANet, self).__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Stage 1: Initial feature extraction
        self.stage1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=15, stride=3, padding=7),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Stage 2: Refined feature extraction
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Stage 3: Higher-level features
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Stage 4: Deep feature extraction
        self.stage4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Stage 5: Final convolutional features
        self.stage5 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Calculate the size after convolutions for adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using appropriate strategies."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        
        return x
    
    def get_features(self, x: torch.Tensor, layer: str = 'stage5') -> torch.Tensor:
        """
        Extract features from a specific layer.
        
        Args:
            x: Input tensor
            layer: Layer name to extract features from
        
        Returns:
            Feature tensor from the specified layer
        """
        x = self.stage1(x)
        if layer == 'stage1':
            return x
            
        x = self.stage2(x)
        if layer == 'stage2':
            return x
            
        x = self.stage3(x)
        if layer == 'stage3':
            return x
            
        x = self.stage4(x)
        if layer == 'stage4':
            return x
            
        x = self.stage5(x)
        if layer == 'stage5':
            return x
        
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        
        return x

class ROCFDataset(Dataset):
    """
    Custom dataset class for Rey-Osterrieth Complex Figure Test images.
    """
    
    def __init__(self, images: np.ndarray, scores: np.ndarray, 
                 transform: Optional[transforms.Compose] = None):
        """
        Initialize dataset.
        
        Args:
            images: Array of images (N, H, W, C)
            scores: Array of scores (N,)
            transform: Optional transforms to apply
        """
        self.images = images
        self.scores = scores
        self.transform = transform
        
        # Ensure proper data types
        if self.images.dtype != np.uint8:
            if self.images.max() <= 1.0:
                self.images = (self.images * 255).astype(np.uint8)
            else:
                self.images = self.images.astype(np.uint8)
        
        self.scores = self.scores.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = self.images[idx]
        score = self.scores[idx]
        
        # Convert to PIL Image for transforms
        if len(image.shape) == 3:
            image = Image.fromarray(image)
        else:
            # Handle grayscale
            image = Image.fromarray(image, mode='L').convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(score, dtype=torch.float32)

def create_model(num_classes: int = 1, dropout_rate: float = 0.5, 
                input_channels: int = 3) -> SketchANet:
    """
    Create a new Sketch-a-Net model instance.
    
    Args:
        num_classes: Number of output classes
        dropout_rate: Dropout probability
        input_channels: Number of input channels
    
    Returns:
        Initialized SketchANet model
    """
    model = SketchANet(
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        input_channels=input_channels
    )
    return model

def create_data_transforms(augment: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Create data transforms for training and validation.
    
    Args:
        augment: Whether to apply data augmentation for training
    
    Returns:
        Tuple of (train_transform, val_transform)
    """
    # Base transforms
    base_transforms = [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ]
    
    # Training transforms with augmentation
    if augment:
        train_transforms = [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                 saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ]
    else:
        train_transforms = base_transforms.copy()
    
    train_transform = transforms.Compose(train_transforms)
    val_transform = transforms.Compose(base_transforms)
    
    return train_transform, val_transform

class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 15, min_delta: float = 0.001, 
                 restore_best_weights: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        
        self.best_score = None
        self.best_weights = None
        self.wait = 0
        self.stopped_epoch = 0
    
    def __call__(self, score: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation score (higher is better)
            model: Model to potentially save weights from
        
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        elif score > self.best_score + self.min_delta:
            self.best_score = score
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = self.wait
                if self.restore_best_weights and self.best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        
        return False

def train_epoch(model: nn.Module, train_loader: DataLoader, 
                optimizer: optim.Optimizer, criterion: nn.Module,
                device: torch.device) -> float:
    """
    Train the model for one epoch.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
    
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for images, targets in train_loader:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(images).squeeze()
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches

def validate_epoch(model: nn.Module, val_loader: DataLoader,
                  criterion: nn.Module, device: torch.device) -> Tuple[float, float, float]:
    """
    Validate the model for one epoch.
    
    Args:
        model: Model to validate
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to validate on
    
    Returns:
        Tuple of (loss, correlation, mae)
    """
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []
    
    with torch.no_grad():
        for images, batch_targets in val_loader:
            images = images.to(device)
            batch_targets = batch_targets.to(device)
            
            outputs = model(images).squeeze()
            loss = criterion(outputs, batch_targets)
            
            total_loss += loss.item()
            predictions.extend(outputs.cpu().numpy())
            targets.extend(batch_targets.cpu().numpy())
    
    # Calculate metrics
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    correlation = pearsonr(predictions, targets)[0] if len(np.unique(targets)) > 1 else 0.0
    mae = mean_absolute_error(targets, predictions)
    avg_loss = total_loss / len(val_loader)
    
    return avg_loss, correlation, mae

def train_cv_single_fold(model: nn.Module, train_loader: DataLoader, 
                        val_loader: DataLoader, num_epochs: int,
                        learning_rate: float, weight_decay: float,
                        device: torch.device, patience: int = 15,
                        min_delta: float = 0.001) -> Dict[str, Any]:
    """
    Train model for a single cross-validation fold.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Maximum number of epochs
        learning_rate: Learning rate
        weight_decay: Weight decay
        device: Device to train on
        patience: Early stopping patience
        min_delta: Early stopping minimum delta
    
    Returns:
        Dictionary with training results
    """
    # Setup optimizer and criterion
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    
    # Setup early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_correlation': [],
        'val_mae': []
    }
    
    best_correlation = -np.inf
    
    for epoch in range(num_epochs):
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validation
        val_loss, val_correlation, val_mae = validate_epoch(model, val_loader, criterion, device)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_correlation'].append(val_correlation)
        history['val_mae'].append(val_mae)
        
        # Update best correlation
        if val_correlation > best_correlation:
            best_correlation = val_correlation
        
        # Early stopping check
        if early_stopping(val_correlation, model):
            break
    
    return {
        'history': history,
        'best_correlation': best_correlation,
        'final_correlation': val_correlation,
        'final_mae': val_mae,
        'epochs_trained': len(history['train_loss'])
    }

def save_model(model: nn.Module, model_path: Path, params: Dict[str, Any]):
    """
    Save model and parameters.
    
    Args:
        model: Model to save
        model_path: Path to save model
        params: Parameters to save
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model state
    torch.save(model.state_dict(), model_path)
    
    # Save parameters
    params_path = model_path.with_suffix('.json')
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)

def load_model_for_inference(model_path: str, params_path: str, 
                           device: torch.device) -> nn.Module:
    """
    Load model for inference.
    
    Args:
        model_path: Path to model file
        params_path: Path to parameters file
        device: Device to load model on
    
    Returns:
        Loaded model ready for inference
    """
    # Load parameters
    with open(params_path, 'r') as f:
        params = json.load(f)
    
    # Create model
    model = create_model(
        num_classes=params.get('num_classes', 1),
        dropout_rate=params.get('dropout_rate', 0.5),
        input_channels=params.get('input_channels', 3)
    )
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    return model

def predict_batch(model: nn.Module, batch: torch.Tensor, 
                 device: torch.device) -> torch.Tensor:
    """
    Predict on a batch of data.
    
    Args:
        model: Model for prediction
        batch: Batch of input data
        device: Device to run prediction on
    
    Returns:
        Predictions tensor
    """
    model.eval()
    batch = batch.to(device)
    
    with torch.no_grad():
        predictions = model(batch).squeeze()
    
    return predictions

def calculate_model_complexity(model: nn.Module) -> Dict[str, int]:
    """
    Calculate model complexity metrics.
    
    Args:
        model: Model to analyze
    
    Returns:
        Dictionary with complexity metrics
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
    }

# Example usage and testing
if __name__ == "__main__":
    # Create model
    model = create_model()
    
    # Print model information
    complexity = calculate_model_complexity(model)
    print(f"Model created with {complexity['total_parameters']:,} parameters")
    print(f"Model size: {complexity['model_size_mb']:.2f} MB")
    
    # Test with dummy data
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print("Model test successful!")
