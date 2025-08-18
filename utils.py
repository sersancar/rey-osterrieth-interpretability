#!/usr/bin/env python3
"""
Utility functions for Rey-Osterrieth Complex Figure Test Analysis

This module provides essential utility functions including:
- Data loading and preprocessing
- Cross-validation setup
- Logging configuration
- Image processing utilities
- Prediction generation

Authors: Research Team
Date: August 2025
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import cv2
from PIL import Image
import warnings

# Conditional imports that may not be available in all environments
try:
    import torch
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
    _DataLoader = DataLoader
except ImportError:
    torch = None
    _DataLoader = None
    TORCH_AVAILABLE = False
warnings.filterwarnings('ignore')

def setup_logging(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        name: Logger name
        log_file: Optional log file path
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def load_data(csv_file: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load and preprocess data from CSV file.
    
    Args:
        csv_file: Path to the CSV file
    
    Returns:
        Tuple of (features, labels, feature_names)
    """
    logger = logging.getLogger(__name__)
    
    # Load CSV data
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")
    
    df = pd.read_csv(csv_file)
    logger.info(f"✓ Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
    
    # Extract features and labels
    # Assuming the CSV has image paths and corresponding scores
    if 'image_path' not in df.columns or 'score' not in df.columns:
        logger.warning("Expected 'image_path' and 'score' columns not found")
        logger.info(f"Available columns: {list(df.columns)}")
        
        # Try to infer structure
        image_cols = [col for col in df.columns if 'image' in col.lower() or 'path' in col.lower()]
        score_cols = [col for col in df.columns if 'score' in col.lower() or 'total' in col.lower()]
        
        if image_cols and score_cols:
            image_col = image_cols[0]
            score_col = score_cols[0]
            logger.info(f"Using '{image_col}' as image column and '{score_col}' as score column")
        else:
            # Fallback: assume first column is image path, last is score
            image_col = df.columns[0]
            score_col = df.columns[-1]
            logger.info(f"Fallback: using '{image_col}' and '{score_col}'")
    else:
        image_col = 'image_path'
        score_col = 'score'
    
    # Load images
    images = []
    labels = []
    valid_indices = []
    
    data_dir = csv_file.parent
    
    for idx, row in df.iterrows():
        try:
            # Get image path
            img_path = row[image_col]
            if not os.path.isabs(img_path):
                img_path = data_dir / img_path
            else:
                img_path = Path(img_path)
            
            # Load and preprocess image
            if img_path.exists():
                image = load_and_preprocess_image(img_path)
                if image is not None:
                    images.append(image)
                    labels.append(float(row[score_col]))
                    valid_indices.append(idx)
            else:
                logger.warning(f"Image not found: {img_path}")
                
        except Exception as e:
            logger.warning(f"Error processing row {idx}: {e}")
            continue
    
    if not images:
        raise ValueError("No valid images found")
    
    X = np.array(images)
    y = np.array(labels)
    
    logger.info(f"✓ Loaded {len(X)} valid images")
    logger.info(f"✓ Score range: {y.min():.2f} - {y.max():.2f}")
    
    # Feature names (for compatibility)
    feature_names = [f"pixel_{i}" for i in range(X.reshape(X.shape[0], -1).shape[1])]
    
    return X, y, feature_names

def load_and_preprocess_image(image_path: Path, target_size: Tuple[int, int] = (224, 224)) -> Optional[np.ndarray]:
    """
    Load and preprocess a single image.
    
    Args:
        image_path: Path to the image
        target_size: Target image size (width, height)
    
    Returns:
        Preprocessed image array or None if failed
    """
    try:
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, target_size)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        return image
        
    except Exception as e:
        logging.getLogger(__name__).warning(f"Error loading image {image_path}: {e}")
        return None

def create_cv_splits(X: np.ndarray, y: np.ndarray, n_splits: int = 16, 
                    random_state: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create cross-validation splits.
    
    Args:
        X: Features array
        y: Labels array
        n_splits: Number of CV splits
        random_state: Random state for reproducibility
    
    Returns:
        List of (train_indices, val_indices) tuples
    """
    logger = logging.getLogger(__name__)
    
    # Use stratified splits if possible (for classification-like scoring)
    try:
        # Bin continuous scores for stratification
        n_bins = min(10, len(np.unique(y)))
        y_binned = pd.cut(y, bins=n_bins, labels=False)
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(skf.split(X, y_binned))
        logger.info(f"✓ Created {n_splits} stratified CV splits")
        
    except Exception as e:
        logger.warning(f"Stratified split failed ({e}), using regular KFold")
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(kf.split(X))
        logger.info(f"✓ Created {n_splits} regular CV splits")
    
    return splits

def generate_predictions(model_file: str, params_file: str, output_file: str, 
                        fold: int) -> bool:
    """
    Generate predictions using a trained model.
    
    Args:
        model_file: Path to the saved model
        params_file: Path to the model parameters
        output_file: Path to save predictions
        fold: Fold number for reference
    
    Returns:
        Success status
    """
    logger = logging.getLogger(__name__)
    
    try:
        import config
        from sketch_a_net_model import load_model_for_inference, predict_batch
        
        # Check if torch is available
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for prediction generation")
        
        try:
            from torchvision import transforms
        except ImportError:
            raise ImportError("torchvision is required for prediction generation")
        
        # Setup device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Generating predictions on {device}")
        
        # Load model
        model = load_model_for_inference(model_file, params_file, device)
        logger.info("✓ Model loaded successfully")
        
        # Load data
        X, y, _ = load_data(config.CSV_FILE)
        logger.info(f"✓ Loaded {len(X)} samples for prediction")
        
        # Data transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Generate predictions in batches
        predictions = []
        batch_size = 32
        
        for i in range(0, len(X), batch_size):
            batch_X = X[i:i+batch_size]
            
            # Apply transforms
            batch_tensors = []
            for img in batch_X:
                # Convert to PIL format expected by transforms
                img_uint8 = (img * 255).astype(np.uint8)
                tensor = transform(img_uint8)
                batch_tensors.append(tensor)
            
            batch_tensor = torch.stack(batch_tensors)
            
            # Predict
            batch_preds = predict_batch(model, batch_tensor, device)
            if batch_preds.ndim == 0:
                batch_preds = [batch_preds.item()]
            elif batch_preds.ndim == 1:
                batch_preds = batch_preds.tolist()
            
            predictions.extend(batch_preds)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'sample_idx': range(len(predictions)),
            'actual_score': y,
            'predicted_score': predictions,
            'fold': fold,
            'absolute_error': np.abs(np.array(predictions) - y)
        })
        
        # Calculate metrics
        correlation = np.corrcoef(predictions, y)[0, 1] if len(np.unique(y)) > 1 else 0.0
        mae = np.mean(np.abs(np.array(predictions) - y))
        rmse = np.sqrt(np.mean((np.array(predictions) - y) ** 2))
        
        # Add summary row
        summary_row = pd.DataFrame({
            'sample_idx': [-1],
            'actual_score': [np.mean(y)],
            'predicted_score': [np.mean(predictions)],
            'fold': [fold],
            'absolute_error': [mae],
            'correlation': [correlation],
            'rmse': [rmse]
        })
        
        results_df = pd.concat([results_df, summary_row], ignore_index=True)
        
        # Save predictions
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_file, index=False)
        
        logger.info(f"✓ Predictions saved to {output_file}")
        logger.info(f"✓ Correlation: {correlation:.4f}")
        logger.info(f"✓ MAE: {mae:.4f}")
        logger.info(f"✓ RMSE: {rmse:.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error generating predictions: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def calculate_prediction_quality_categories(predictions: np.ndarray, 
                                           actual: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Categorize predictions by quality for analysis.
    
    Args:
        predictions: Predicted scores
        actual: Actual scores
    
    Returns:
        Dictionary mapping quality categories to sample indices
    """
    errors = np.abs(predictions - actual)
    percentiles = np.percentile(errors, [25, 50, 75])
    
    categories = {
        'best': np.where(errors <= percentiles[0])[0],
        'normal': np.where((errors > percentiles[0]) & (errors <= percentiles[1]))[0],
        'median': np.where((errors > percentiles[1]) & (errors <= percentiles[2]))[0],
        'worst': np.where(errors > percentiles[2])[0]
    }
    
    return categories

def create_image_summary_stats(images: np.ndarray) -> Dict[str, float]:
    """
    Calculate summary statistics for a set of images.
    
    Args:
        images: Array of images
    
    Returns:
        Dictionary of statistics
    """
    stats = {
        'mean_intensity': np.mean(images),
        'std_intensity': np.std(images),
        'min_intensity': np.min(images),
        'max_intensity': np.max(images),
        'num_images': len(images)
    }
    
    return stats

def save_analysis_metadata(output_dir: Path, metadata: Dict[str, Any]):
    """
    Save analysis metadata to JSON file.
    
    Args:
        output_dir: Output directory
        metadata: Metadata dictionary
    """
    import json
    
    metadata_file = output_dir / 'analysis_metadata.json'
    
    # Convert numpy types to Python types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    # Clean metadata
    clean_metadata = {}
    for key, value in metadata.items():
        clean_metadata[key] = convert_numpy(value)
    
    # Save
    with open(metadata_file, 'w') as f:
        json.dump(clean_metadata, f, indent=2)

def validate_image_data(images: np.ndarray, labels: np.ndarray) -> Tuple[bool, List[str]]:
    """
    Validate image data and labels.
    
    Args:
        images: Image array
        labels: Labels array
    
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check shapes
    if len(images) != len(labels):
        errors.append(f"Mismatch: {len(images)} images vs {len(labels)} labels")
    
    # Check image format
    if images.ndim != 4:
        errors.append(f"Expected 4D image array, got {images.ndim}D")
    
    # Check value ranges
    if np.min(images) < 0 or np.max(images) > 1:
        errors.append(f"Image values out of range [0,1]: [{np.min(images):.3f}, {np.max(images):.3f}]")
    
    # Check for NaN/inf
    if np.any(np.isnan(images)) or np.any(np.isinf(images)):
        errors.append("Images contain NaN or inf values")
    
    if np.any(np.isnan(labels)) or np.any(np.isinf(labels)):
        errors.append("Labels contain NaN or inf values")
    
    return len(errors) == 0, errors

def create_data_loaders(X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, 
                       val_idx: np.ndarray, batch_size: int = 32, 
                       num_workers: int = 4) -> Tuple[Any, Any]:
    """
    Create training and validation data loaders.
    
    Args:
        X: Feature array
        y: Label array
        train_idx: Training indices
        val_idx: Validation indices
        batch_size: Batch size
        num_workers: Number of worker processes
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for data loaders")
    
    from sketch_a_net_model import ROCFDataset
    try:
        from torchvision import transforms
    except ImportError:
        raise ImportError("torchvision is required for data loaders")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = ROCFDataset(X[train_idx], y[train_idx], transform=train_transform)
    val_dataset = ROCFDataset(X[val_idx], y[val_idx], transform=val_transform)
    
    # Create data loaders
    train_loader = _DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = _DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader
