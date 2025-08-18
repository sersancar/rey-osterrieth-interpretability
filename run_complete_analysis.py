#!/usr/bin/env python3
"""
Complete Rey-Osterrieth Complex Figure Test Analysis Pipeline

This script orchestrates the complete analysis pipeline for ROCFT data,
including model training, interpretability analysis, and result compilation.

Key features:
- Automated cross-validation training
- Three interpretability methods (Grad-CAM, Integrated Gradients, Occlusion)
- Dynamic model naming and path management
- Comprehensive logging and error handling
- Checkpoint resumption capability
- Multi-GPU support for parallel processing

Authors: Research Team
Date: August 2025
"""

import os
import sys
import argparse
import logging
import json
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Add the script directory to Python path
sys.path.append(str(Path(__file__).parent))

# Import configuration and utilities
from config import ModelConfig, setup_logging, auto_detect_best_model

def setup_environment():
    """Setup the analysis environment."""
    # Set environment variables for optimal performance
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    
    # Import with proper environment
    try:
        import torch
        import numpy as np
        
        # Set random seeds for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        return True
    except ImportError as e:
        logging.error(f"Failed to import required packages: {e}")
        return False

def validate_analysis_prerequisites(config: ModelConfig) -> bool:
    """
    Validate that all prerequisites for analysis are met.
    
    Args:
        config: Configuration object
    
    Returns:
        True if all prerequisites are met
    """
    checks = []
    
    # Check if trained model exists
    model_exists = config.best_model_path.exists()
    checks.append(("Trained model", model_exists))
    
    # Check if data files exist
    data_exists = config.base_data_path.exists() if hasattr(config, 'base_data_path') else True
    checks.append(("Data files", data_exists))
    
    # Check output directories
    output_dir_exists = config.output_dir.exists()
    checks.append(("Output directory", output_dir_exists))
    
    # Log results
    logging.info("Prerequisite validation:")
    all_passed = True
    for check_name, passed in checks:
        status = "✓" if passed else "✗"
        logging.info(f"  {status} {check_name}")
        all_passed = all_passed and passed
    
    return all_passed

def run_training_pipeline(config: ModelConfig, force_retrain: bool = False) -> bool:
    """
    Run the complete training pipeline.
    
    Args:
        config: Configuration object
        force_retrain: Whether to force retraining even if model exists
    
    Returns:
        True if training completed successfully
    """
    try:
        # Check if model already exists and we're not forcing retrain
        if config.best_model_path.exists() and not force_retrain:
            logging.info(f"Model already exists at {config.best_model_path}")
            logging.info("Skipping training (use --force-retrain to override)")
            return True
        
        # Import training module
        from train_sketch_a_net import run_hyperparameter_optimization
        
        logging.info("Starting training pipeline...")
        
        # Run hyperparameter optimization and training
        study_results = run_hyperparameter_optimization(
            n_trials=config.n_trials,
            timeout=config.timeout_hours * 3600 if config.timeout_hours else None
        )
        
        if study_results:
            logging.info("Training completed successfully")
            
            # Auto-detect the best model
            best_model_info = auto_detect_best_model(config.models_dir)
            if best_model_info:
                config.update_paths(best_model_info['fold'], best_model_info['trial'])
                logging.info(f"Best model detected: {config.model_name}")
            
            return True
        else:
            logging.error("Training failed")
            return False
            
    except Exception as e:
        logging.error(f"Training pipeline failed: {e}")
        logging.error(traceback.format_exc())
        return False

def run_interpretability_analysis(config: ModelConfig, methods: List[str] = None) -> Dict[str, bool]:
    """
    Run interpretability analysis with specified methods.
    
    Args:
        config: Configuration object
        methods: List of methods to run (default: all)
    
    Returns:
        Dictionary with method success status
    """
    if methods is None:
        methods = ['grad_cam', 'integrated_gradients', 'occlusion_sensitivity']
    
    results = {}
    
    for method in methods:
        try:
            logging.info(f"Running {method} analysis...")
            
            if method == 'grad_cam':
                from grad_cam_analysis import main as grad_cam_main
                success = grad_cam_main()
                
            elif method == 'integrated_gradients':
                from integrated_gradients_analysis import main as ig_main
                success = ig_main()
                
            elif method == 'occlusion_sensitivity':
                from occlusion_sensitivity_analysis import main as os_main
                success = os_main()
                
            else:
                logging.warning(f"Unknown method: {method}")
                success = False
            
            results[method] = success
            
            if success:
                logging.info(f"{method} analysis completed successfully")
            else:
                logging.error(f"{method} analysis failed")
                
        except Exception as e:
            logging.error(f"Error in {method} analysis: {e}")
            logging.error(traceback.format_exc())
            results[method] = False
    
    return results

def compile_analysis_results(config: ModelConfig) -> Dict[str, Any]:
    """
    Compile all analysis results into a comprehensive report.
    
    Args:
        config: Configuration object
    
    Returns:
        Dictionary with compiled results
    """
    results = {
        'timestamp': datetime.now().isoformat(),
        'model_info': {
            'name': config.model_name,
            'path': str(config.best_model_path),
            'exists': config.best_model_path.exists()
        },
        'analysis_results': {},
        'output_files': {}
    }
    
    # Check for training results
    training_log = config.output_dir / 'training_log.json'
    if training_log.exists():
        try:
            with open(training_log, 'r') as f:
                results['training_results'] = json.load(f)
        except Exception as e:
            logging.warning(f"Could not load training results: {e}")
    
    # Check for interpretability results
    methods = ['grad_cam', 'integrated_gradients', 'occlusion_sensitivity']
    
    for method in methods:
        method_dir = config.output_dir / method
        if method_dir.exists():
            results['analysis_results'][method] = {
                'output_dir': str(method_dir),
                'files': [str(f) for f in method_dir.glob('*') if f.is_file()]
            }
    
    # Check for visualization files
    viz_files = list(config.output_dir.glob('*.png')) + list(config.output_dir.glob('*.jpg'))
    if viz_files:
        results['output_files']['visualizations'] = [str(f) for f in viz_files]
    
    # Check for result files
    result_files = list(config.output_dir.glob('*.csv')) + list(config.output_dir.glob('*.json'))
    if result_files:
        results['output_files']['data'] = [str(f) for f in result_files]
    
    return results

def save_analysis_summary(config: ModelConfig, results: Dict[str, Any]):
    """
    Save analysis summary to file.
    
    Args:
        config: Configuration object
        results: Compiled results dictionary
    """
    try:
        summary_path = config.output_dir / 'analysis_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logging.info(f"Analysis summary saved to {summary_path}")
        
        # Also create a human-readable summary
        readable_summary = config.output_dir / 'analysis_summary.txt'
        with open(readable_summary, 'w') as f:
            f.write("Rey-Osterrieth Complex Figure Test Analysis Summary\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Timestamp: {results['timestamp']}\n")
            f.write(f"Model: {results['model_info']['name']}\n")
            f.write(f"Model exists: {results['model_info']['exists']}\n\n")
            
            if 'training_results' in results:
                f.write("Training Results:\n")
                f.write("-" * 20 + "\n")
                training = results['training_results']
                if 'best_correlation' in training:
                    f.write(f"Best correlation: {training['best_correlation']:.4f}\n")
                if 'best_mae' in training:
                    f.write(f"Best MAE: {training['best_mae']:.4f}\n")
                f.write("\n")
            
            f.write("Analysis Methods:\n")
            f.write("-" * 20 + "\n")
            for method, info in results['analysis_results'].items():
                f.write(f"{method}: {len(info['files'])} files generated\n")
            
            if results['output_files']:
                f.write("\nOutput Files:\n")
                f.write("-" * 20 + "\n")
                for category, files in results['output_files'].items():
                    f.write(f"{category}: {len(files)} files\n")
        
        logging.info(f"Readable summary saved to {readable_summary}")
        
    except Exception as e:
        logging.error(f"Failed to save analysis summary: {e}")

def cleanup_intermediate_files(config: ModelConfig, keep_models: bool = True):
    """
    Clean up intermediate files to save space.
    
    Args:
        config: Configuration object
        keep_models: Whether to keep model checkpoint files
    """
    try:
        logging.info("Cleaning up intermediate files...")
        
        # Remove temporary files
        temp_patterns = ['*.tmp', '*.temp', '__pycache__']
        for pattern in temp_patterns:
            for temp_file in config.output_dir.glob(pattern):
                if temp_file.is_file():
                    temp_file.unlink()
                elif temp_file.is_dir():
                    import shutil
                    shutil.rmtree(temp_file)
        
        # Optionally remove model checkpoints (keep only best)
        if not keep_models:
            models_dir = config.models_dir
            if models_dir.exists():
                for model_file in models_dir.glob('*.pth'):
                    if model_file != config.best_model_path:
                        model_file.unlink()
                        logging.info(f"Removed intermediate model: {model_file}")
        
        logging.info("Cleanup completed")
        
    except Exception as e:
        logging.warning(f"Cleanup failed: {e}")

def main():
    """Main analysis pipeline."""
    parser = argparse.ArgumentParser(description='Rey-Osterrieth Complex Figure Test Analysis')
    parser.add_argument('--config-file', type=str, help='Path to configuration file')
    parser.add_argument('--force-retrain', action='store_true', 
                       help='Force retraining even if model exists')
    parser.add_argument('--skip-training', action='store_true', 
                       help='Skip training phase')
    parser.add_argument('--methods', nargs='+', 
                       choices=['grad_cam', 'integrated_gradients', 'occlusion_sensitivity'],
                       help='Interpretability methods to run')
    parser.add_argument('--output-dir', type=str, help='Output directory override')
    parser.add_argument('--verbose', action='store_true', help='Verbose logging')
    parser.add_argument('--cleanup', action='store_true', help='Clean up intermediate files')
    parser.add_argument('--keep-models', action='store_true', help='Keep all model checkpoints')
    
    args = parser.parse_args()
    
    try:
        # Setup environment
        if not setup_environment():
            return 1
        
        # Load configuration
        config = ModelConfig()
        if args.config_file:
            config.load_from_file(args.config_file)
        
        # Override output directory if specified
        if args.output_dir:
            config.output_dir = Path(args.output_dir)
            config.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        log_level = logging.DEBUG if args.verbose else logging.INFO
        setup_logging(log_level=log_level, log_file=config.output_dir / 'analysis.log')
        
        logging.info("Starting Rey-Osterrieth Complex Figure Test Analysis")
        logging.info(f"Configuration: {config.model_name}")
        logging.info(f"Output directory: {config.output_dir}")
        
        # Auto-detect best model if it exists
        if not args.force_retrain and not args.skip_training:
            best_model_info = auto_detect_best_model(config.models_dir)
            if best_model_info:
                config.update_paths(best_model_info['fold'], best_model_info['trial'])
                logging.info(f"Auto-detected best model: {config.model_name}")
        
        # Validate prerequisites
        if not validate_analysis_prerequisites(config):
            logging.warning("Some prerequisites not met, continuing anyway...")
        
        # Training phase
        training_success = True
        if not args.skip_training:
            training_success = run_training_pipeline(config, args.force_retrain)
            if not training_success:
                logging.error("Training failed, stopping analysis")
                return 1
        
        # Interpretability analysis phase
        analysis_methods = args.methods or ['grad_cam', 'integrated_gradients', 'occlusion_sensitivity']
        analysis_results = run_interpretability_analysis(config, analysis_methods)
        
        # Check if any analysis succeeded
        successful_methods = [method for method, success in analysis_results.items() if success]
        if not successful_methods:
            logging.warning("No interpretability analysis methods succeeded")
        else:
            logging.info(f"Successful analyses: {', '.join(successful_methods)}")
        
        # Compile and save results
        logging.info("Compiling analysis results...")
        compiled_results = compile_analysis_results(config)
        compiled_results['analysis_success'] = analysis_results
        save_analysis_summary(config, compiled_results)
        
        # Cleanup if requested
        if args.cleanup:
            cleanup_intermediate_files(config, args.keep_models)
        
        # Final summary
        logging.info("Analysis pipeline completed")
        logging.info(f"Results saved to: {config.output_dir}")
        
        # Return exit code based on success
        overall_success = training_success and any(analysis_results.values())
        return 0 if overall_success else 1
        
    except KeyboardInterrupt:
        logging.info("Analysis interrupted by user")
        return 130
    
    except Exception as e:
        logging.error(f"Analysis pipeline failed with error: {e}")
        logging.error(traceback.format_exc())
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
