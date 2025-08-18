#!/usr/bin/env python3
"""
Configuration file for Rey-Osterrieth Complex Figure Test Analysis

This module provides centralized configuration management including:
- Data file paths and model parameters
- Dynamic naming based on best model selection
- Auto-detection of optimal trial/fold combinations
- Directory structure and output organization
- Cross-validation and training parameters

Authors: Research Team
Date: August 2025
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import numpy as np

# ============================================================================
# BASE CONFIGURATION
# ============================================================================

# Project metadata
PROJECT_NAME = "Rey-Osterrieth Complex Figure Test Analysis"
VERSION = "2.0.0"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# Base directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RESULTS_BASE_DIR = BASE_DIR / "results"
MODELS_BASE_DIR = BASE_DIR / "models"
LOGS_BASE_DIR = BASE_DIR / "logs"

# Data configuration
CSV_FILE = DATA_DIR / "REI_COMPLEX_TEST_DATA.csv"
IMAGE_COLUMN = "image_path"
SCORE_COLUMN = "total_score"

# Training parameters
N_SPLITS = 16
N_TRIALS = 100
RANDOM_STATE = 42
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 15
MIN_DELTA = 0.001

# Model parameters
INPUT_SIZE = (224, 224)
NUM_CLASSES = 1  # Regression
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# Hardware configuration
USE_CUDA = True
NUM_WORKERS = 4
PIN_MEMORY = True

# ============================================================================
# DYNAMIC MODEL CONFIGURATION
# ============================================================================

class ModelConfig:
    """Dynamic model configuration that adapts based on best model selection."""
    
    def __init__(self):
        self.best_fold = None
        self.best_trial = None
        self.best_score = None
        self.auto_detected = False
        self._update_paths()
    
    def set_best_model(self, fold: int, trial: int, score: float = None):
        """Set the best model configuration."""
        self.best_fold = fold
        self.best_trial = trial
        self.best_score = score
        self.auto_detected = True
        self._update_paths()
        
        # Log the update
        print(f"✓ Model config updated: fold{fold}_trial_{trial}" + 
              (f" (score: {score:.4f})" if score else ""))
    
    def _update_paths(self):
        """Update all paths based on current best model."""
        if self.best_fold is not None and self.best_trial is not None:
            self.model_name = f"fold{self.best_fold}_trial_{self.best_trial}"
            
            # Model files
            self.model_file = MODELS_BASE_DIR / f"{self.model_name}_model.pth"
            self.params_file = MODELS_BASE_DIR / f"{self.model_name}_params.json"
            
            # Results directories
            self.results_dir = RESULTS_BASE_DIR / f"results_{self.model_name}"
            self.grad_cam_dir = RESULTS_BASE_DIR / f"grad_cam_{self.model_name}"
            self.integrated_gradients_dir = RESULTS_BASE_DIR / f"integrated_gradients_{self.model_name}"
            self.occlusion_sensitivity_dir = RESULTS_BASE_DIR / f"occlusion_sensitivity_{self.model_name}"
            
            # Prediction files
            self.predictions_file = self.results_dir / f"predictions_{self.model_name}.csv"
            self.summary_file = self.results_dir / f"analysis_summary_{self.model_name}.json"
        else:
            # Default configuration
            self.model_name = "default"
            self.model_file = MODELS_BASE_DIR / "default_model.pth"
            self.params_file = MODELS_BASE_DIR / "default_params.json"
            self.results_dir = RESULTS_BASE_DIR / "results_default"
            self.grad_cam_dir = RESULTS_BASE_DIR / "grad_cam_default"
            self.integrated_gradients_dir = RESULTS_BASE_DIR / "integrated_gradients_default"
            self.occlusion_sensitivity_dir = RESULTS_BASE_DIR / "occlusion_sensitivity_default"
            self.predictions_file = self.results_dir / "predictions_default.csv"
            self.summary_file = self.results_dir / "analysis_summary_default.json"
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get current model information."""
        return {
            'best_fold': self.best_fold,
            'best_trial': self.best_trial,
            'best_score': self.best_score,
            'model_name': self.model_name,
            'auto_detected': self.auto_detected
        }
    
    def ensure_directories(self):
        """Ensure all necessary directories exist."""
        directories = [
            MODELS_BASE_DIR,
            LOGS_BASE_DIR,
            self.results_dir,
            self.grad_cam_dir,
            self.integrated_gradients_dir,
            self.occlusion_sensitivity_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

# Global model configuration instance
MODEL_CONFIG = ModelConfig()

# ============================================================================
# AUTO-DETECTION SYSTEM
# ============================================================================

def auto_detect_best_model() -> Optional[Tuple[int, int, float]]:
    """
    Auto-detect the best model from existing files and training logs.
    
    Returns:
        Tuple of (fold, trial, score) if found, None otherwise
    """
    best_fold, best_trial, best_score = None, None, -np.inf
    
    # Method 1: Check for study database
    study_db = BASE_DIR / "optuna_study_sketch_a_net.db"
    if study_db.exists():
        try:
            import optuna
            study = optuna.load_study(
                study_name="sketch_a_net_optimization",
                storage=f"sqlite:///{study_db}"
            )
            
            if study.best_trial is not None:
                best_value = study.best_value
                params = study.best_params
                
                # Extract fold and trial from user attributes or params
                if 'fold' in study.best_trial.user_attrs and 'trial' in study.best_trial.user_attrs:
                    fold = study.best_trial.user_attrs['fold']
                    trial = study.best_trial.user_attrs['trial']
                    return fold, trial, best_value
                    
        except Exception as e:
            print(f"Warning: Could not load Optuna study: {e}")
    
    # Method 2: Check existing model files
    model_files = list(MODELS_BASE_DIR.glob("fold*_trial_*_model.pth"))
    if model_files:
        # Parse file names to find available models
        available_models = []
        for model_file in model_files:
            try:
                # Extract fold and trial from filename
                name_parts = model_file.stem.split('_')
                fold_idx = name_parts.index('fold') if 'fold' in name_parts else -1
                trial_idx = name_parts.index('trial') if 'trial' in name_parts else -1
                
                if fold_idx >= 0 and trial_idx >= 0:
                    fold_str = name_parts[fold_idx][4:]  # Remove 'fold' prefix
                    trial_str = name_parts[trial_idx + 1]  # Next element after 'trial'
                    
                    fold = int(fold_str)
                    trial = int(trial_str)
                    available_models.append((fold, trial))
                    
            except (ValueError, IndexError):
                continue
        
        if available_models:
            # Use the first available model (could be enhanced with actual performance data)
            fold, trial = available_models[0]
            return fold, trial, 0.0
    
    # Method 3: Check results directories
    result_dirs = list(RESULTS_BASE_DIR.glob("*fold*_trial_*"))
    if result_dirs:
        # Parse directory names
        for result_dir in result_dirs:
            try:
                name_parts = result_dir.name.split('_')
                for i, part in enumerate(name_parts):
                    if part.startswith('fold') and i + 2 < len(name_parts):
                        fold = int(part[4:])
                        if name_parts[i + 1] == 'trial':
                            trial = int(name_parts[i + 2])
                            return fold, trial, 0.0
            except (ValueError, IndexError):
                continue
    
    return None

def setup_model_configuration():
    """Setup model configuration with auto-detection."""
    detected = auto_detect_best_model()
    
    if detected:
        fold, trial, score = detected
        MODEL_CONFIG.set_best_model(fold, trial, score)
        print(f"✓ Auto-detected best model: fold{fold}_trial_{trial}")
    else:
        print("ℹ No existing model detected, using default configuration")
    
    # Ensure directories exist
    MODEL_CONFIG.ensure_directories()

# ============================================================================
# ANALYSIS CONFIGURATION
# ============================================================================

# Interpretability analysis configuration
GRAD_CAM_CONFIG = {
    'target_layer': 'features',
    'samples_per_category': 10,
    'alpha': 0.4,
    'results_subdir': f'grad_cam_{MODEL_CONFIG.model_name}'
}

INTEGRATED_GRADIENTS_CONFIG = {
    'n_steps': 50,
    'baseline_type': 'zero',
    'samples_per_category': 8,
    'results_subdir': f'integrated_gradients_{MODEL_CONFIG.model_name}'
}

OCCLUSION_SENSITIVITY_CONFIG = {
    'sliding_window_shapes': (12, 12),
    'strides': (6, 6),
    'baseline_value': 0.0,
    'samples_per_category': 6,
    'results_subdir': f'occlusion_sensitivity_{MODEL_CONFIG.model_name}'
}

# Results structure
RESULTS_STRUCTURE = {
    'grad_cam': MODEL_CONFIG.grad_cam_dir,
    'integrated_gradients': MODEL_CONFIG.integrated_gradients_dir,
    'occlusion_sensitivity': MODEL_CONFIG.occlusion_sensitivity_dir,
    'predictions': MODEL_CONFIG.predictions_file,
    'summary': MODEL_CONFIG.summary_file
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

def setup_logging(name: str, log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Setup logging configuration."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Default log file
LOG_FILE = LOGS_BASE_DIR / f"analysis_{TIMESTAMP}.log"

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_model_path() -> Path:
    """Get the current model file path."""
    return MODEL_CONFIG.model_file

def get_params_path() -> Path:
    """Get the current model parameters file path."""
    return MODEL_CONFIG.params_file

def get_results_dir() -> Path:
    """Get the current results directory."""
    return MODEL_CONFIG.results_dir

def get_predictions_file() -> Path:
    """Get the current predictions file path."""
    return MODEL_CONFIG.predictions_file

def update_best_model(fold: int, trial: int, score: float = None):
    """Update the best model configuration."""
    MODEL_CONFIG.set_best_model(fold, trial, score)
    
    # Update analysis configurations
    GRAD_CAM_CONFIG['results_subdir'] = f'grad_cam_{MODEL_CONFIG.model_name}'
    INTEGRATED_GRADIENTS_CONFIG['results_subdir'] = f'integrated_gradients_{MODEL_CONFIG.model_name}'
    OCCLUSION_SENSITIVITY_CONFIG['results_subdir'] = f'occlusion_sensitivity_{MODEL_CONFIG.model_name}'
    
    # Update results structure
    RESULTS_STRUCTURE.update({
        'grad_cam': MODEL_CONFIG.grad_cam_dir,
        'integrated_gradients': MODEL_CONFIG.integrated_gradients_dir,
        'occlusion_sensitivity': MODEL_CONFIG.occlusion_sensitivity_dir,
        'predictions': MODEL_CONFIG.predictions_file,
        'summary': MODEL_CONFIG.summary_file
    })

def get_config_summary() -> Dict[str, Any]:
    """Get a summary of the current configuration."""
    return {
        'project': PROJECT_NAME,
        'version': VERSION,
        'timestamp': TIMESTAMP,
        'model_config': MODEL_CONFIG.get_model_info(),
        'training': {
            'n_splits': N_SPLITS,
            'n_trials': N_TRIALS,
            'batch_size': BATCH_SIZE,
            'max_epochs': MAX_EPOCHS
        },
        'data': {
            'csv_file': str(CSV_FILE),
            'image_column': IMAGE_COLUMN,
            'score_column': SCORE_COLUMN
        },
        'paths': {
            'models_dir': str(MODELS_BASE_DIR),
            'results_dir': str(MODEL_CONFIG.results_dir),
            'logs_dir': str(LOGS_BASE_DIR)
        }
    }

def save_config(output_file: Path):
    """Save current configuration to file."""
    config_data = get_config_summary()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(config_data, f, indent=2)

# ============================================================================
# INITIALIZATION
# ============================================================================

# Auto-setup when module is imported
if __name__ != "__main__":
    setup_model_configuration()

# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    """Command-line interface for configuration management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Configuration management for ROCFT Analysis")
    parser.add_argument('--detect', action='store_true', help='Run auto-detection')
    parser.add_argument('--set-model', nargs=3, metavar=('FOLD', 'TRIAL', 'SCORE'), 
                       help='Set best model manually')
    parser.add_argument('--info', action='store_true', help='Show configuration info')
    parser.add_argument('--save', metavar='FILE', help='Save configuration to file')
    
    args = parser.parse_args()
    
    if args.detect:
        setup_model_configuration()
    
    if args.set_model:
        fold, trial, score = int(args.set_model[0]), int(args.set_model[1]), float(args.set_model[2])
        update_best_model(fold, trial, score)
    
    if args.info:
        config_summary = get_config_summary()
        print(json.dumps(config_summary, indent=2))
    
    if args.save:
        save_config(Path(args.save))
        print(f"Configuration saved to: {args.save}")

if __name__ == "__main__":
    main()
