#!/usr/bin/env python3
"""
Checkpoint Manager for Rey-Osterrieth Complex Figure Test Analysis Pipeline

This module manages pipeline checkpoints to enable:
- Resumable training across multiple sessions
- Progress tracking and state persistence
- Efficient recovery from interruptions
- Pipeline state validation

Authors: Research Team
Date: August 2025
"""

import os
import json
import pickle
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import hashlib
import shutil

class CheckpointManager:
    """
    Manages checkpoints for the analysis pipeline to enable resumable training
    and progress tracking.
    """
    
    def __init__(self, base_dir: Path, experiment_name: str = "experiment"):
        """
        Initialize checkpoint manager.
        
        Args:
            base_dir: Base directory for checkpoints
            experiment_name: Name of the experiment
        """
        self.base_dir = Path(base_dir)
        self.experiment_name = experiment_name
        self.checkpoint_dir = self.base_dir / "checkpoints" / experiment_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize checkpoint metadata
        self.metadata_file = self.checkpoint_dir / "metadata.json"
        self.state_file = self.checkpoint_dir / "pipeline_state.pkl"
        
        self._load_or_create_metadata()
    
    def _load_or_create_metadata(self):
        """Load existing metadata or create new metadata structure."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.metadata = json.load(f)
            self.logger.info(f"✓ Loaded existing metadata for experiment '{self.experiment_name}'")
        else:
            self.metadata = {
                'experiment_name': self.experiment_name,
                'created_at': datetime.now().isoformat(),
                'last_updated': datetime.now().isoformat(),
                'version': '1.0',
                'completed_steps': [],
                'failed_steps': [],
                'current_phase': 'initialization',
                'total_folds': 0,
                'completed_folds': 0,
                'best_model_info': None,
                'config_hash': None
            }
            self._save_metadata()
            self.logger.info(f"✓ Created new metadata for experiment '{self.experiment_name}'")
    
    def _save_metadata(self):
        """Save metadata to file."""
        self.metadata['last_updated'] = datetime.now().isoformat()
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def _calculate_config_hash(self, config_dict: Dict[str, Any]) -> str:
        """Calculate hash of configuration for validation."""
        # Remove dynamic fields that shouldn't affect hash
        stable_config = {k: v for k, v in config_dict.items() 
                        if k not in ['TIMESTAMP', 'OUTPUT_DIR', 'LOG_FILE']}
        
        config_str = json.dumps(stable_config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()
    
    def save_checkpoint(self, step: str, data: Dict[str, Any], 
                       config: Optional[Dict[str, Any]] = None) -> bool:
        """
        Save a checkpoint for a specific step.
        
        Args:
            step: Step identifier (e.g., 'training_fold_0', 'analysis_gradcam')
            data: Data to save for this step
            config: Optional configuration to validate against
        
        Returns:
            Success status
        """
        try:
            # Validate configuration if provided
            if config:
                config_hash = self._calculate_config_hash(config)
                if self.metadata['config_hash'] is None:
                    self.metadata['config_hash'] = config_hash
                elif self.metadata['config_hash'] != config_hash:
                    self.logger.warning("Configuration hash mismatch - experiment may have changed")
            
            # Create step-specific checkpoint
            step_file = self.checkpoint_dir / f"{step}.pkl"
            with open(step_file, 'wb') as f:
                pickle.dump(data, f)
            
            # Update metadata
            if step not in self.metadata['completed_steps']:
                self.metadata['completed_steps'].append(step)
            
            # Remove from failed steps if it was there
            if step in self.metadata['failed_steps']:
                self.metadata['failed_steps'].remove(step)
            
            self._save_metadata()
            
            self.logger.info(f"✓ Saved checkpoint for step: {step}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint for {step}: {e}")
            return False
    
    def load_checkpoint(self, step: str) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint data for a specific step.
        
        Args:
            step: Step identifier
        
        Returns:
            Loaded data or None if not found
        """
        try:
            step_file = self.checkpoint_dir / f"{step}.pkl"
            if step_file.exists():
                with open(step_file, 'rb') as f:
                    data = pickle.load(f)
                self.logger.info(f"✓ Loaded checkpoint for step: {step}")
                return data
            else:
                self.logger.debug(f"No checkpoint found for step: {step}")
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint for {step}: {e}")
            return None
    
    def mark_step_failed(self, step: str, error_msg: str = ""):
        """
        Mark a step as failed.
        
        Args:
            step: Step identifier
            error_msg: Error message for debugging
        """
        if step not in self.metadata['failed_steps']:
            self.metadata['failed_steps'].append(step)
        
        # Remove from completed steps if it was there
        if step in self.metadata['completed_steps']:
            self.metadata['completed_steps'].remove(step)
        
        # Save error details
        error_file = self.checkpoint_dir / f"{step}_error.txt"
        with open(error_file, 'w') as f:
            f.write(f"Failed at: {datetime.now().isoformat()}\n")
            f.write(f"Error: {error_msg}\n")
        
        self._save_metadata()
        self.logger.error(f"✗ Marked step as failed: {step}")
    
    def is_step_completed(self, step: str) -> bool:
        """Check if a step has been completed."""
        return step in self.metadata['completed_steps']
    
    def is_step_failed(self, step: str) -> bool:
        """Check if a step has failed."""
        return step in self.metadata['failed_steps']
    
    def get_completed_steps(self) -> List[str]:
        """Get list of completed steps."""
        return self.metadata['completed_steps'].copy()
    
    def get_failed_steps(self) -> List[str]:
        """Get list of failed steps."""
        return self.metadata['failed_steps'].copy()
    
    def save_pipeline_state(self, state: Dict[str, Any]) -> bool:
        """
        Save overall pipeline state.
        
        Args:
            state: Pipeline state dictionary
        
        Returns:
            Success status
        """
        try:
            with open(self.state_file, 'wb') as f:
                pickle.dump(state, f)
            
            # Update metadata with key state information
            if 'current_fold' in state:
                self.metadata['current_fold'] = state['current_fold']
            if 'total_folds' in state:
                self.metadata['total_folds'] = state['total_folds']
            if 'phase' in state:
                self.metadata['current_phase'] = state['phase']
            
            self._save_metadata()
            self.logger.info("✓ Saved pipeline state")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save pipeline state: {e}")
            return False
    
    def load_pipeline_state(self) -> Optional[Dict[str, Any]]:
        """
        Load overall pipeline state.
        
        Returns:
            Pipeline state or None if not found
        """
        try:
            if self.state_file.exists():
                with open(self.state_file, 'rb') as f:
                    state = pickle.load(f)
                self.logger.info("✓ Loaded pipeline state")
                return state
            else:
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to load pipeline state: {e}")
            return None
    
    def update_best_model_info(self, fold: int, trial: int, score: float, 
                              model_path: str, params_path: str):
        """
        Update information about the best model found.
        
        Args:
            fold: Best fold number
            trial: Best trial number
            score: Best validation score
            model_path: Path to the best model file
            params_path: Path to the best parameters file
        """
        self.metadata['best_model_info'] = {
            'fold': fold,
            'trial': trial,
            'score': score,
            'model_path': model_path,
            'params_path': params_path,
            'updated_at': datetime.now().isoformat()
        }
        self._save_metadata()
        self.logger.info(f"✓ Updated best model info: fold{fold}_trial_{trial} (score: {score:.4f})")
    
    def get_best_model_info(self) -> Optional[Dict[str, Any]]:
        """Get information about the best model."""
        return self.metadata.get('best_model_info')
    
    def get_resumable_steps(self) -> List[str]:
        """
        Get list of steps that can be resumed (failed but not completed).
        
        Returns:
            List of step identifiers that can be resumed
        """
        all_steps = [
            'data_loading',
            'cv_splits_creation',
            'hyperparameter_optimization',
            'model_training',
            'best_model_selection',
            'prediction_generation',
            'gradcam_analysis',
            'integrated_gradients_analysis',
            'occlusion_sensitivity_analysis',
            'results_compilation'
        ]
        
        resumable = []
        for step in all_steps:
            if not self.is_step_completed(step):
                resumable.append(step)
        
        return resumable
    
    def cleanup_old_checkpoints(self, keep_last_n: int = 5):
        """
        Cleanup old checkpoint files to save space.
        
        Args:
            keep_last_n: Number of recent checkpoints to keep per step
        """
        try:
            # Group checkpoint files by step
            step_files = {}
            for file_path in self.checkpoint_dir.glob("*.pkl"):
                if file_path.name == "pipeline_state.pkl":
                    continue
                    
                step_name = file_path.stem
                if step_name not in step_files:
                    step_files[step_name] = []
                step_files[step_name].append(file_path)
            
            # Sort by modification time and keep only recent ones
            cleaned_count = 0
            for step, files in step_files.items():
                if len(files) > keep_last_n:
                    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                    for old_file in files[keep_last_n:]:
                        old_file.unlink()
                        cleaned_count += 1
            
            if cleaned_count > 0:
                self.logger.info(f"✓ Cleaned up {cleaned_count} old checkpoint files")
            
        except Exception as e:
            self.logger.error(f"Failed to cleanup checkpoints: {e}")
    
    def create_backup(self, backup_name: Optional[str] = None) -> bool:
        """
        Create a backup of the entire checkpoint directory.
        
        Args:
            backup_name: Optional backup name, defaults to timestamp
        
        Returns:
            Success status
        """
        try:
            if backup_name is None:
                backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            backup_dir = self.base_dir / "backups" / backup_name
            backup_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy checkpoint directory
            shutil.copytree(self.checkpoint_dir, backup_dir / "checkpoints", dirs_exist_ok=True)
            
            self.logger.info(f"✓ Created backup: {backup_dir}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create backup: {e}")
            return False
    
    def restore_from_backup(self, backup_name: str) -> bool:
        """
        Restore checkpoints from a backup.
        
        Args:
            backup_name: Name of the backup to restore
        
        Returns:
            Success status
        """
        try:
            backup_dir = self.base_dir / "backups" / backup_name / "checkpoints"
            
            if not backup_dir.exists():
                self.logger.error(f"Backup not found: {backup_name}")
                return False
            
            # Remove current checkpoints
            if self.checkpoint_dir.exists():
                shutil.rmtree(self.checkpoint_dir)
            
            # Restore from backup
            shutil.copytree(backup_dir, self.checkpoint_dir)
            
            # Reload metadata
            self._load_or_create_metadata()
            
            self.logger.info(f"✓ Restored from backup: {backup_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to restore from backup: {e}")
            return False
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current progress.
        
        Returns:
            Progress summary dictionary
        """
        total_steps = len([
            'data_loading', 'cv_splits_creation', 'hyperparameter_optimization',
            'model_training', 'best_model_selection', 'prediction_generation',
            'gradcam_analysis', 'integrated_gradients_analysis',
            'occlusion_sensitivity_analysis', 'results_compilation'
        ])
        
        completed_steps = len(self.metadata['completed_steps'])
        failed_steps = len(self.metadata['failed_steps'])
        
        summary = {
            'experiment_name': self.experiment_name,
            'current_phase': self.metadata.get('current_phase', 'unknown'),
            'total_steps': total_steps,
            'completed_steps': completed_steps,
            'failed_steps': failed_steps,
            'progress_percentage': (completed_steps / total_steps) * 100,
            'total_folds': self.metadata.get('total_folds', 0),
            'completed_folds': self.metadata.get('completed_folds', 0),
            'best_model': self.metadata.get('best_model_info'),
            'last_updated': self.metadata.get('last_updated'),
            'resumable_steps': self.get_resumable_steps()
        }
        
        return summary
    
    def print_progress_summary(self):
        """Print a formatted progress summary."""
        summary = self.get_progress_summary()
        
        print("\n" + "="*60)
        print(f"CHECKPOINT PROGRESS SUMMARY: {summary['experiment_name']}")
        print("="*60)
        print(f"Current Phase: {summary['current_phase']}")
        print(f"Progress: {summary['completed_steps']}/{summary['total_steps']} steps ({summary['progress_percentage']:.1f}%)")
        
        if summary['failed_steps'] > 0:
            print(f"Failed Steps: {summary['failed_steps']}")
        
        if summary['total_folds'] > 0:
            print(f"CV Folds: {summary['completed_folds']}/{summary['total_folds']}")
        
        if summary['best_model']:
            best = summary['best_model']
            print(f"Best Model: fold{best['fold']}_trial_{best['trial']} (score: {best['score']:.4f})")
        
        if summary['resumable_steps']:
            print(f"Resumable Steps: {', '.join(summary['resumable_steps'][:3])}{'...' if len(summary['resumable_steps']) > 3 else ''}")
        
        print(f"Last Updated: {summary['last_updated']}")
        print("="*60)

def create_checkpoint_manager(base_dir: Path, experiment_name: str = None) -> CheckpointManager:
    """
    Factory function to create a checkpoint manager.
    
    Args:
        base_dir: Base directory for checkpoints
        experiment_name: Optional experiment name, defaults to timestamp
    
    Returns:
        CheckpointManager instance
    """
    if experiment_name is None:
        experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    return CheckpointManager(base_dir, experiment_name)
