#!/usr/bin/env python3
"""
Rey-Osterrieth Complex Figure Test - Training Pipeline

This script implements the complete training pipeline including:
- Hyperparameter optimization using Optuna
- Cross-validation training with parallel GPU support
- Best model selection and evaluation
- Prediction generation for interpretability analysis

Features:
- Dynamic file naming based on trial/fold combinations
- Multi-GPU training support with proper process management
- Comprehensive checkpointing and recovery
- Automatic best model detection and configuration updates

Usage:
    python train_sketch_a_net.py

Authors: Research Team
Date: August 2025
"""

import os
import sys
import json
import logging
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import configuration
import config
from sketch_a_net_model import SketchANet, train_cv_single_fold
from utils import setup_logging, load_data, create_cv_splits
from checkpoint_manager import CheckpointManager

def setup_multiprocessing():
    """Setup multiprocessing for CUDA compatibility."""
    # Set spawn method for CUDA compatibility
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

def optimize_hyperparameters(X, y, cv_splits, n_trials=500):
    """
    Optimize hyperparameters using Optuna.
    
    Args:
        X: Input features
        y: Target labels
        cv_splits: Cross-validation splits
        n_trials: Number of optimization trials
    
    Returns:
        Best trial results
    """
    import optuna
    from optuna.samplers import TPESampler
    
    logger = logging.getLogger(__name__)
    logger.info(f"🔍 Starting hyperparameter optimization with {n_trials} trials...")
    
    # Create study
    study_name = "sketch_a_net_optimization"
    storage = f"sqlite:///{config.SCRIPT_DIR}/optuna_study_sketch_a_net.db"
    
    sampler = TPESampler(seed=config.TRAINING_CONFIG['random_state'])
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=study_name,
        storage=storage,
        load_if_exists=True
    )
    
    def objective(trial):
        """Optuna objective function."""
        # Sample hyperparameters
        params = {}
        for param_name, param_config in config.HYPERPARAMETER_SPACE.items():
            if param_config['type'] == 'loguniform':
                params[param_name] = trial.suggest_loguniform(
                    param_name, param_config['low'], param_config['high']
                )
            elif param_config['type'] == 'uniform':
                params[param_name] = trial.suggest_uniform(
                    param_name, param_config['low'], param_config['high']
                )
            elif param_config['type'] == 'int':
                params[param_name] = trial.suggest_int(
                    param_name, param_config['low'], param_config['high']
                )
            elif param_config['type'] == 'categorical':
                params[param_name] = trial.suggest_categorical(
                    param_name, param_config['choices']
                )
        
        # Quick validation with reduced epochs for hyperparameter search
        quick_config = config.get_training_config()
        quick_config['num_epochs'] = min(50, quick_config['num_epochs'])
        quick_config['early_stopping_patience'] = min(10, quick_config['early_stopping_patience'])
        
        try:
            # Train on first few folds for quick evaluation
            scores = []
            max_folds = min(4, len(cv_splits))  # Use only first 4 folds for speed
            
            for fold_idx in range(max_folds):
                train_idx, val_idx = cv_splits[fold_idx]
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # Train single fold
                score = train_cv_single_fold(
                    fold_idx, X_train, X_val, y_train, y_val, 
                    params, trial.number, quick_config, logger
                )
                
                if score is not None:
                    scores.append(score)
                
                # Early stopping if performance is poor
                if len(scores) >= 2 and max(scores) < 0.3:
                    break
            
            if not scores:
                return 0.0
            
            avg_score = sum(scores) / len(scores)
            logger.info(f"Trial {trial.number}: {avg_score:.4f} (avg of {len(scores)} folds)")
            return avg_score
            
        except Exception as e:
            logger.error(f"Trial {trial.number} failed: {e}")
            return 0.0
    
    # Run optimization
    study.optimize(objective, n_trials=n_trials, timeout=None)
    
    # Get best trial
    best_trial = study.best_trial
    logger.info(f"✓ Best trial: {best_trial.number}")
    logger.info(f"✓ Best score: {best_trial.value:.4f}")
    logger.info(f"✓ Best params: {best_trial.params}")
    
    return best_trial

def train_full_cv(X, y, cv_splits, best_params, trial_number):
    """
    Train full cross-validation with best parameters.
    
    Args:
        X: Input features
        y: Target labels
        cv_splits: Cross-validation splits
        best_params: Best hyperparameters from optimization
        trial_number: Trial number for file naming
    
    Returns:
        CV results and best fold information
    """
    logger = logging.getLogger(__name__)
    logger.info(f"🚀 Starting full cross-validation training...")
    logger.info(f"📊 Training {len(cv_splits)} folds with trial {trial_number}")
    
    # Get training configuration
    training_config = config.get_training_config()
    
    # Prepare parallel training
    setup_multiprocessing()
    
    # Check available GPUs
    gpu_config = config.get_device_config()
    available_gpus = config.TRAINING_CONFIG['available_gpus']
    
    if gpu_config['cuda_available'] and available_gpus:
        logger.info(f"🔥 Using GPUs: {available_gpus}")
        # Use parallel training with multiple processes
        max_workers = len(available_gpus)
    else:
        logger.info("💻 Using CPU training")
        max_workers = min(4, mp.cpu_count())
    
    # Train all folds
    cv_results = []
    
    if max_workers > 1 and len(cv_splits) > 1:
        # Parallel training
        logger.info(f"🔄 Training folds in parallel with {max_workers} workers")
        
        with mp.Pool(processes=max_workers) as pool:
            # Prepare arguments for each fold
            fold_args = []
            for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                fold_args.append((
                    fold_idx, X_train, X_val, y_train, y_val,
                    best_params, trial_number, training_config, None
                ))
            
            # Execute parallel training
            results = pool.starmap(train_cv_single_fold, fold_args)
            cv_results = [r for r in results if r is not None]
    else:
        # Sequential training
        logger.info("🔄 Training folds sequentially")
        
        for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            score = train_cv_single_fold(
                fold_idx, X_train, X_val, y_train, y_val,
                best_params, trial_number, training_config, logger
            )
            
            if score is not None:
                cv_results.append(score)
    
    if not cv_results:
        logger.error("❌ No successful fold training results")
        return None, None
    
    # Calculate statistics
    mean_score = sum(cv_results) / len(cv_results)
    logger.info(f"✓ Cross-validation completed")
    logger.info(f"📊 Mean CV score: {mean_score:.4f}")
    logger.info(f"📊 Std CV score: {(sum([(s - mean_score)**2 for s in cv_results]) / len(cv_results))**0.5:.4f}")
    
    # Find best fold
    best_fold_idx = cv_results.index(max(cv_results))
    best_fold_score = cv_results[best_fold_idx]
    
    logger.info(f"🏆 Best fold: {best_fold_idx} (score: {best_fold_score:.4f})")
    
    # Save detailed results
    results_data = {
        'trial_number': trial_number,
        'best_params': best_params,
        'cv_scores': cv_results,
        'mean_score': mean_score,
        'best_fold': best_fold_idx,
        'best_fold_score': best_fold_score,
        'num_folds': len(cv_results)
    }
    
    # Save to models directory
    results_file = config.MODELS_DIR / f'cv_detailed_results_trial_{trial_number}.csv'
    
    import pandas as pd
    df_results = pd.DataFrame({
        'fold': range(len(cv_results)),
        'score': cv_results,
        'trial': [trial_number] * len(cv_results)
    })
    df_results.to_csv(results_file, index=False)
    
    # Save comprehensive evaluation
    eval_file = config.MODELS_DIR / f'comprehensive_evaluation_trial_{trial_number}.json'
    with open(eval_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    logger.info(f"💾 Results saved to {results_file}")
    
    return results_data, best_fold_idx

def select_best_model_and_generate_predictions(trial_number, best_fold):
    """
    Select the best model and generate predictions for interpretability analysis.
    
    Args:
        trial_number: Trial number
        best_fold: Best fold index
    
    Returns:
        Success status
    """
    logger = logging.getLogger(__name__)
    logger.info(f"🎯 Selecting best model and generating predictions...")
    
    # Find the best model file
    best_model_file = config.MODELS_DIR / f'cv_fold_{best_fold}_trial_{trial_number}.pth'
    
    if not best_model_file.exists():
        logger.error(f"❌ Best model file not found: {best_model_file}")
        return False
    
    # Copy to analysis model location with standard name
    analysis_model_file = config.MODELS_DIR / f'best_model_for_analysis_trial_{trial_number}.pth'
    
    import shutil
    shutil.copy2(best_model_file, analysis_model_file)
    logger.info(f"📄 Best model copied to: {analysis_model_file}")
    
    # Copy parameters file
    params_file = config.MODELS_DIR / f'best_params_cv_trial_{trial_number}.json'
    if params_file.exists():
        logger.info(f"📄 Parameters file available: {params_file}")
    
    # Generate predictions for the best fold
    try:
        from utils import generate_predictions
        
        predictions_file = config.MODELS_DIR / f'predictions_fold{best_fold}_trial_{trial_number}.csv'
        
        success = generate_predictions(
            model_file=str(analysis_model_file),
            params_file=str(params_file),
            output_file=str(predictions_file),
            fold=best_fold
        )
        
        if success:
            logger.info(f"📊 Predictions generated: {predictions_file}")
            
            # Update configuration with best model info
            config.set_best_model_config(
                trial=trial_number,
                fold=best_fold,
                model_file=str(analysis_model_file),
                params_file=str(params_file),
                predictions_file=str(predictions_file)
            )
            
            return True
        else:
            logger.error("❌ Failed to generate predictions")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error generating predictions: {e}")
        return False

def main():
    """Main training pipeline."""
    logger = setup_logging('sketch_a_net_training')
    logger.info("🧠 Rey-Osterrieth Complex Figure Test - Training Pipeline")
    logger.info("=" * 80)
    
    try:
        # Load configuration
        training_config = config.get_training_config()
        logger.info(f"⚙️ Training mode: {config.TRAINING_CONFIG['mode']}")
        logger.info(f"📊 Trials: {training_config['n_trials']}")
        logger.info(f"📊 Epochs: {training_config['num_epochs']}")
        
        # Setup checkpoint manager
        checkpoint_manager = CheckpointManager(config.SCRIPT_DIR / '.pipeline_checkpoints.json')
        
        # Check if we should resume from checkpoint
        if checkpoint_manager.should_resume('training_complete'):
            logger.info("✓ Training already completed - skipping to final steps")
            # Try to auto-detect and configure best model
            if config.auto_detect_best_model():
                logger.info("✓ Best model configuration loaded")
                return True
        
        # Load data
        logger.info("📂 Loading data...")
        X, y, feature_names = load_data(config.CSV_FILE)
        logger.info(f"✓ Loaded {len(X)} samples with {len(feature_names)} features")
        
        # Create cross-validation splits
        logger.info("🔀 Creating cross-validation splits...")
        cv_splits = create_cv_splits(X, y, n_splits=training_config['cv_folds'])
        logger.info(f"✓ Created {len(cv_splits)} CV folds")
        
        # Check for hyperparameter optimization checkpoint
        best_trial = None
        if not checkpoint_manager.should_resume('hyperparameter_optimization'):
            # Hyperparameter optimization
            best_trial = optimize_hyperparameters(
                X, y, cv_splits, n_trials=training_config['n_trials']
            )
            
            if best_trial is None:
                logger.error("❌ Hyperparameter optimization failed")
                return False
            
            # Save best parameters
            params_file = config.MODELS_DIR / f'best_params_cv_trial_{best_trial.number}.json'
            config.MODELS_DIR.mkdir(exist_ok=True)
            
            with open(params_file, 'w') as f:
                json.dump(best_trial.params, f, indent=2)
            
            logger.info(f"💾 Best parameters saved to: {params_file}")
            checkpoint_manager.save_checkpoint('hyperparameter_optimization', {
                'trial_number': best_trial.number,
                'best_params': best_trial.params,
                'best_score': best_trial.value
            })
        
        else:
            # Load from checkpoint
            checkpoint = checkpoint_manager.load_checkpoint('hyperparameter_optimization')
            best_trial_number = checkpoint['trial_number']
            best_params = checkpoint['best_params']
            logger.info(f"📂 Resuming from hyperparameter optimization checkpoint")
            logger.info(f"✓ Best trial: {best_trial_number}")
            
            # Create mock trial object
            class MockTrial:
                def __init__(self, number, params, value):
                    self.number = number
                    self.params = params
                    self.value = value
            
            best_trial = MockTrial(best_trial_number, best_params, checkpoint['best_score'])
        
        # Check for full CV training checkpoint
        if not checkpoint_manager.should_resume('full_cv_training'):
            # Full cross-validation training
            cv_results, best_fold = train_full_cv(
                X, y, cv_splits, best_trial.params, best_trial.number
            )
            
            if cv_results is None:
                logger.error("❌ Cross-validation training failed")
                return False
            
            checkpoint_manager.save_checkpoint('full_cv_training', {
                'trial_number': best_trial.number,
                'best_fold': best_fold,
                'cv_results': cv_results
            })
        
        else:
            # Load from checkpoint  
            checkpoint = checkpoint_manager.load_checkpoint('full_cv_training')
            best_fold = checkpoint['best_fold']
            logger.info(f"📂 Resuming from CV training checkpoint")
            logger.info(f"✓ Best fold: {best_fold}")
        
        # Model selection and prediction generation
        if not checkpoint_manager.should_resume('model_selection'):
            success = select_best_model_and_generate_predictions(
                best_trial.number, best_fold
            )
            
            if not success:
                logger.error("❌ Model selection and prediction generation failed")
                return False
            
            checkpoint_manager.save_checkpoint('model_selection', {
                'trial_number': best_trial.number,
                'best_fold': best_fold,
                'completed': True
            })
        
        # Mark training as complete
        checkpoint_manager.save_checkpoint('training_complete', {
            'trial_number': best_trial.number,
            'best_fold': best_fold,
            'timestamp': str(pd.Timestamp.now())
        })
        
        logger.info("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"🏆 Best trial: {best_trial.number}")
        logger.info(f"🏆 Best fold: {best_fold}")
        logger.info(f"🏆 Ready for interpretability analysis!")
        
        return True
        
    except Exception as e:
        logger.error(f"💥 Training pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    import pandas as pd
    success = main()
    sys.exit(0 if success else 1)
