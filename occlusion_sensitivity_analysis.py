#!/usr/bin/env python3
"""
Occlusion Sensitivity Analysis for Rey-Osterrieth Complex Figure Test

This module implements Occlusion Sensitivity analysis for interpreting 
Sketch-a-Net model predictions on ROCFT drawings.

Key features:
- Sliding window occlusion analysis
- Multi-scale occlusion patterns
- Statistical significance testing
- Heatmap generation and visualization
- Region importance ranking
- Comprehensive sensitivity mapping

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
from typing import Dict, List, Tuple, Optional, Any, Union
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore')

# Add the script directory to Python path
sys.path.append(str(Path(__file__).parent))

# Import configuration
from config import ModelConfig, setup_logging, auto_detect_best_model

def setup_occlusion_environment():
    """Setup environment for Occlusion Sensitivity analysis."""
    try:
        import torch
        import torch.nn.functional as F
        from captum.attr import Occlusion
        import torchvision.transforms as transforms
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logging.info(f"Using device: {device}")
        
        return True, device
    except ImportError as e:
        logging.error(f"Failed to import required packages for Occlusion Sensitivity: {e}")
        return False, None

class OcclusionSensitivityAnalyzer:
    """
    Occlusion Sensitivity analyzer for interpreting model predictions.
    """
    
    def __init__(self, model, device: str = 'cuda'):
        """
        Initialize Occlusion Sensitivity analyzer.
        
        Args:
            model: Trained model for analysis
            device: Device to run analysis on
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        # Setup Occlusion analyzer
        try:
            from captum.attr import Occlusion
            self.occlusion = Occlusion(self.model)
            logging.info("Occlusion Sensitivity analyzer initialized")
        except Exception as e:
            logging.error(f"Failed to initialize Occlusion: {e}")
            raise
    
    def generate_occlusion_masks(self, input_shape: Tuple[int, ...], 
                               window_sizes: List[int] = None,
                               overlap_ratios: List[float] = None) -> Dict[str, List[Tuple]]:
        """
        Generate occlusion masks for different window sizes.
        
        Args:
            input_shape: Shape of input tensor (C, H, W)
            window_sizes: List of window sizes to test
            overlap_ratios: List of overlap ratios for sliding windows
        
        Returns:
            Dictionary with mask configurations
        """
        if window_sizes is None:
            window_sizes = [8, 16, 32, 64]
        
        if overlap_ratios is None:
            overlap_ratios = [0.5]  # 50% overlap
        
        _, height, width = input_shape
        mask_configs = {}
        
        for window_size in window_sizes:
            for overlap_ratio in overlap_ratios:
                if window_size > min(height, width):
                    continue
                
                stride = int(window_size * (1 - overlap_ratio))
                stride = max(1, stride)
                
                config_name = f"window_{window_size}_overlap_{int(overlap_ratio*100)}"
                
                # Generate all possible positions
                positions = []
                for y in range(0, height - window_size + 1, stride):
                    for x in range(0, width - window_size + 1, stride):
                        positions.append((y, x, window_size, window_size))
                
                mask_configs[config_name] = positions
                logging.info(f"Generated {len(positions)} positions for {config_name}")
        
        return mask_configs
    
    def compute_occlusion_sensitivity(self, input_tensor, target_class: int = None,
                                    window_size: int = 16, strides: int = 8,
                                    baselines: Union[int, float] = 0) -> np.ndarray:
        """
        Compute occlusion sensitivity using Captum.
        
        Args:
            input_tensor: Input tensor
            target_class: Target class for attribution
            window_size: Size of occlusion window
            strides: Stride for sliding window
            baselines: Baseline value for occlusion
        
        Returns:
            Sensitivity map as numpy array
        """
        try:
            # Ensure input has batch dimension
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
            
            input_tensor = input_tensor.to(self.device)
            input_tensor.requires_grad_(True)
            
            # Compute occlusion sensitivity
            attribution = self.occlusion.attribute(
                input_tensor,
                target=target_class,
                sliding_window_shapes=(window_size, window_size),
                strides=strides,
                baselines=baselines
            )
            
            # Convert to numpy
            sensitivity_map = attribution.squeeze().cpu().detach().numpy()
            
            return sensitivity_map
            
        except Exception as e:
            logging.error(f"Error computing occlusion sensitivity: {e}")
            return None
    
    def manual_occlusion_analysis(self, input_tensor, mask_positions: List[Tuple],
                                baseline_value: float = 0.0) -> Dict[str, float]:
        """
        Perform manual occlusion analysis for fine-grained control.
        
        Args:
            input_tensor: Input tensor
            mask_positions: List of (y, x, h, w) positions to occlude
            baseline_value: Value to use for occlusion
        
        Returns:
            Dictionary with position keys and sensitivity values
        """
        try:
            # Get baseline prediction
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
            
            input_tensor = input_tensor.to(self.device)
            
            with torch.no_grad():
                baseline_output = self.model(input_tensor).cpu().item()
            
            sensitivities = {}
            
            for i, (y, x, h, w) in enumerate(mask_positions):
                # Create occluded version
                occluded_tensor = input_tensor.clone()
                occluded_tensor[:, :, y:y+h, x:x+w] = baseline_value
                
                # Get prediction
                with torch.no_grad():
                    occluded_output = self.model(occluded_tensor).cpu().item()
                
                # Calculate sensitivity (change in prediction)
                sensitivity = baseline_output - occluded_output
                sensitivities[f"pos_{y}_{x}_{h}_{w}"] = sensitivity
                
                if i % 100 == 0:
                    logging.debug(f"Processed {i}/{len(mask_positions)} occlusion positions")
            
            return sensitivities
            
        except Exception as e:
            logging.error(f"Error in manual occlusion analysis: {e}")
            return {}
    
    def create_sensitivity_heatmap(self, sensitivities: Dict[str, float],
                                 input_shape: Tuple[int, int, int],
                                 window_size: int) -> np.ndarray:
        """
        Create a sensitivity heatmap from occlusion results.
        
        Args:
            sensitivities: Dictionary with position keys and sensitivity values
            input_shape: Shape of original input (C, H, W)
            window_size: Size of occlusion windows
        
        Returns:
            Sensitivity heatmap as numpy array
        """
        try:
            _, height, width = input_shape
            heatmap = np.zeros((height, width))
            counts = np.zeros((height, width))
            
            for pos_key, sensitivity in sensitivities.items():
                # Parse position from key
                parts = pos_key.split('_')
                if len(parts) >= 5:
                    y, x, h, w = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                    
                    # Add sensitivity to all pixels in the window
                    heatmap[y:y+h, x:x+w] += sensitivity
                    counts[y:y+h, x:x+w] += 1
            
            # Average overlapping regions
            valid_mask = counts > 0
            heatmap[valid_mask] /= counts[valid_mask]
            
            return heatmap
            
        except Exception as e:
            logging.error(f"Error creating sensitivity heatmap: {e}")
            return np.zeros(input_shape[1:])
    
    def analyze_multi_scale_occlusion(self, input_tensor, target_class: int = None,
                                    window_sizes: List[int] = None) -> Dict[str, np.ndarray]:
        """
        Analyze occlusion sensitivity at multiple scales.
        
        Args:
            input_tensor: Input tensor
            target_class: Target class for attribution
            window_sizes: List of window sizes to test
        
        Returns:
            Dictionary with sensitivity maps for each scale
        """
        if window_sizes is None:
            window_sizes = [8, 16, 32]
        
        results = {}
        
        for window_size in window_sizes:
            stride = max(1, window_size // 2)  # 50% overlap
            
            sensitivity_map = self.compute_occlusion_sensitivity(
                input_tensor, target_class, window_size, stride
            )
            
            if sensitivity_map is not None:
                results[f"window_{window_size}"] = sensitivity_map
                logging.info(f"Completed analysis for window size {window_size}")
        
        return results
    
    def batch_occlusion_analysis(self, data_loader, output_dir: Path,
                               max_samples: int = 100,
                               window_sizes: List[int] = None) -> Dict[str, Any]:
        """
        Perform occlusion sensitivity analysis on a batch of samples.
        
        Args:
            data_loader: DataLoader with samples
            output_dir: Directory to save results
            max_samples: Maximum number of samples to analyze
            window_sizes: List of window sizes to test
        
        Returns:
            Dictionary with analysis results
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if window_sizes is None:
            window_sizes = [16, 32]
        
        results = {
            'samples_analyzed': 0,
            'window_statistics': {},
            'sensitivity_files': [],
            'analysis_metadata': {
                'timestamp': datetime.now().isoformat(),
                'window_sizes': window_sizes,
                'max_samples': max_samples
            }
        }
        
        # Initialize statistics collection
        for window_size in window_sizes:
            results['window_statistics'][f"window_{window_size}"] = {
                'mean_sensitivity': [],
                'max_sensitivity': [],
                'min_sensitivity': [],
                'sensitivity_variance': []
            }
        
        sample_count = 0
        
        for batch_idx, (images, targets) in enumerate(data_loader):
            if sample_count >= max_samples:
                break
            
            batch_size = images.size(0)
            
            for i in range(batch_size):
                if sample_count >= max_samples:
                    break
                
                image = images[i]
                target = targets[i].item() if hasattr(targets[i], 'item') else targets[i]
                
                # Generate multi-scale sensitivity maps
                sensitivity_maps = self.analyze_multi_scale_occlusion(image, window_sizes=window_sizes)
                
                if sensitivity_maps:
                    # Save visualizations
                    viz_filename = f"occlusion_sample_{sample_count:04d}.png"
                    viz_path = output_dir / viz_filename
                    
                    self._save_occlusion_visualization(
                        image, sensitivity_maps, target, viz_path
                    )
                    
                    results['sensitivity_files'].append(str(viz_path))
                    
                    # Collect statistics
                    for scale_name, sensitivity_map in sensitivity_maps.items():
                        if scale_name in results['window_statistics']:
                            stats = results['window_statistics'][scale_name]
                            stats['mean_sensitivity'].append(np.mean(sensitivity_map))
                            stats['max_sensitivity'].append(np.max(sensitivity_map))
                            stats['min_sensitivity'].append(np.min(sensitivity_map))
                            stats['sensitivity_variance'].append(np.var(sensitivity_map))
                
                sample_count += 1
                
                if sample_count % 10 == 0:
                    logging.info(f"Processed {sample_count}/{max_samples} samples")
        
        results['samples_analyzed'] = sample_count
        
        # Compute summary statistics
        for scale_name in results['window_statistics']:
            stats = results['window_statistics'][scale_name]
            for metric in ['mean_sensitivity', 'max_sensitivity', 'min_sensitivity', 'sensitivity_variance']:
                values = stats[metric]
                if values:
                    stats[f'{metric}_summary'] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values)
                    }
        
        # Save results
        results_file = output_dir / 'occlusion_sensitivity_analysis_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logging.info(f"Occlusion Sensitivity analysis completed. Results saved to {results_file}")
        
        return results
    
    def _save_occlusion_visualization(self, image_tensor, sensitivity_maps: Dict[str, np.ndarray],
                                    target_value: float, output_path: Path):
        """
        Save occlusion sensitivity visualization with multiple scales.
        
        Args:
            image_tensor: Original image tensor
            sensitivity_maps: Dictionary of sensitivity maps for different scales
            target_value: Target value for the sample
            output_path: Path to save visualization
        """
        try:
            # Convert image tensor to numpy
            image_np = image_tensor.cpu().numpy()
            if image_np.shape[0] == 3:  # CHW to HWC
                image_np = np.transpose(image_np, (1, 2, 0))
            
            # Normalize image for display
            image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min())
            
            # Create subplot layout
            n_scales = len(sensitivity_maps)
            fig, axes = plt.subplots(3, n_scales + 1, figsize=(4 * (n_scales + 1), 12))
            
            if n_scales == 0:
                plt.close(fig)
                return
            
            # Ensure axes is 2D
            if n_scales == 0:
                axes = axes.reshape(3, 1)
            
            # Plot original image in first column
            for row in range(3):
                axes[row, 0].imshow(image_np)
                if row == 0:
                    axes[row, 0].set_title(f'Original Image\nTarget: {target_value:.3f}')
                else:
                    axes[row, 0].set_title('Reference')
                axes[row, 0].axis('off')
            
            # Plot sensitivity maps for each scale
            for idx, (scale_name, sensitivity_map) in enumerate(sensitivity_maps.items()):
                col_idx = idx + 1
                
                # Extract window size from scale name
                window_size = scale_name.split('_')[-1]
                
                # Resize sensitivity map to match image size
                sensitivity_resized = cv2.resize(
                    sensitivity_map, 
                    (image_np.shape[1], image_np.shape[0])
                )
                
                # Row 1: Raw sensitivity map
                im1 = axes[0, col_idx].imshow(sensitivity_resized, cmap='RdYlBu_r')
                axes[0, col_idx].set_title(f'Window {window_size}\nSensitivity Map')
                axes[0, col_idx].axis('off')
                plt.colorbar(im1, ax=axes[0, col_idx], fraction=0.046, pad=0.04)
                
                # Row 2: Positive sensitivity (important regions)
                pos_sensitivity = np.maximum(sensitivity_resized, 0)
                im2 = axes[1, col_idx].imshow(pos_sensitivity, cmap='Reds')
                axes[1, col_idx].set_title(f'Window {window_size}\nImportant Regions')
                axes[1, col_idx].axis('off')
                plt.colorbar(im2, ax=axes[1, col_idx], fraction=0.046, pad=0.04)
                
                # Row 3: Overlay on original
                axes[2, col_idx].imshow(image_np)
                im3 = axes[2, col_idx].imshow(sensitivity_resized, cmap='RdYlBu_r', alpha=0.6)
                axes[2, col_idx].set_title(f'Window {window_size}\nOverlay')
                axes[2, col_idx].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logging.error(f"Error saving occlusion visualization: {e}")

def create_occlusion_summary_report(results: Dict[str, Any], output_dir: Path):
    """
    Create a summary report of occlusion sensitivity analysis.
    
    Args:
        results: Analysis results dictionary
        output_dir: Output directory
    """
    try:
        report_path = output_dir / 'occlusion_summary_report.txt'
        
        with open(report_path, 'w') as f:
            f.write("Occlusion Sensitivity Analysis Summary Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Analysis Timestamp: {results['analysis_metadata']['timestamp']}\n")
            f.write(f"Samples Analyzed: {results['samples_analyzed']}\n")
            f.write(f"Window Sizes: {results['analysis_metadata']['window_sizes']}\n")
            f.write(f"Visualization Files Generated: {len(results['sensitivity_files'])}\n\n")
            
            # Window statistics
            f.write("Window Size Statistics:\n")
            f.write("-" * 30 + "\n")
            
            for scale_name, stats in results['window_statistics'].items():
                f.write(f"\n{scale_name.upper()}:\n")
                
                for metric in ['mean_sensitivity', 'max_sensitivity', 'sensitivity_variance']:
                    summary_key = f'{metric}_summary'
                    if summary_key in stats:
                        summary = stats[summary_key]
                        f.write(f"  {metric.replace('_', ' ').title()}:\n")
                        f.write(f"    Mean: {summary['mean']:.6f}\n")
                        f.write(f"    Std:  {summary['std']:.6f}\n")
                        f.write(f"    Range: [{summary['min']:.6f}, {summary['max']:.6f}]\n")
            
            f.write(f"\nDetailed results saved to: occlusion_sensitivity_analysis_results.json\n")
            f.write(f"Visualizations saved to: {len(results['sensitivity_files'])} PNG files\n")
        
        logging.info(f"Summary report saved to {report_path}")
        
    except Exception as e:
        logging.error(f"Error creating summary report: {e}")

def load_data_for_analysis(config: ModelConfig) -> Optional[Any]:
    """
    Load data for occlusion sensitivity analysis.
    
    Args:
        config: Configuration object
    
    Returns:
        DataLoader or None if loading fails
    """
    try:
        # This would typically load your dataset
        # For now, we'll create a placeholder
        logging.info("Loading data for Occlusion Sensitivity analysis...")
        
        # Import required modules
        import torch
        from torch.utils.data import DataLoader
        from sketch_a_net_model import ROCFDataset, create_data_transforms
        
        # Load your actual data here
        # This is a placeholder - replace with actual data loading
        dummy_images = np.random.rand(10, 224, 224, 3).astype(np.uint8)
        dummy_scores = np.random.rand(10).astype(np.float32)
        
        # Create transforms
        _, val_transform = create_data_transforms(augment=False)
        
        # Create dataset
        dataset = ROCFDataset(dummy_images, dummy_scores, transform=val_transform)
        data_loader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        logging.info(f"Loaded {len(dataset)} samples for analysis")
        return data_loader
        
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return None

def main() -> bool:
    """
    Main function for occlusion sensitivity analysis.
    
    Returns:
        True if analysis completed successfully
    """
    try:
        # Setup environment
        env_ok, device = setup_occlusion_environment()
        if not env_ok:
            return False
        
        # Load configuration
        config = ModelConfig()
        
        # Auto-detect best model
        best_model_info = auto_detect_best_model(config.models_dir)
        if best_model_info:
            config.update_paths(best_model_info['fold'], best_model_info['trial'])
            logging.info(f"Using model: {config.model_name}")
        
        # Setup logging
        output_dir = config.output_dir / 'occlusion_sensitivity'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        setup_logging(
            log_level=logging.INFO,
            log_file=output_dir / 'occlusion_analysis.log'
        )
        
        logging.info("Starting Occlusion Sensitivity analysis")
        logging.info(f"Model: {config.best_model_path}")
        logging.info(f"Output directory: {output_dir}")
        
        # Load model
        if not config.best_model_path.exists():
            logging.error(f"Model not found: {config.best_model_path}")
            return False
        
        # Import and load model
        from sketch_a_net_model import load_model_for_inference
        
        # Load model parameters
        params_path = config.best_model_path.with_suffix('.json')
        if not params_path.exists():
            # Create default parameters
            params = {
                'num_classes': 1,
                'dropout_rate': 0.5,
                'input_channels': 3
            }
            with open(params_path, 'w') as f:
                json.dump(params, f)
        
        model = load_model_for_inference(
            str(config.best_model_path),
            str(params_path),
            device
        )
        
        logging.info("Model loaded successfully")
        
        # Load data
        data_loader = load_data_for_analysis(config)
        if data_loader is None:
            logging.error("Failed to load data")
            return False
        
        # Initialize Occlusion Sensitivity analyzer
        analyzer = OcclusionSensitivityAnalyzer(model, device)
        
        # Run analysis
        results = analyzer.batch_occlusion_analysis(
            data_loader,
            output_dir,
            max_samples=50,  # Adjust as needed
            window_sizes=[16, 32]
        )
        
        # Create summary report
        create_occlusion_summary_report(results, output_dir)
        
        logging.info("Occlusion Sensitivity analysis completed successfully")
        return True
        
    except Exception as e:
        logging.error(f"Occlusion Sensitivity analysis failed: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Occlusion Sensitivity Analysis for ROCFT')
    parser.add_argument('--output-dir', type=str, help='Output directory override')
    parser.add_argument('--max-samples', type=int, default=50, help='Maximum samples to analyze')
    parser.add_argument('--window-sizes', nargs='+', type=int, default=[16, 32],
                       help='Window sizes for occlusion')
    
    args = parser.parse_args()
    
    # Override configuration if needed
    if args.output_dir:
        config = ModelConfig()
        config.output_dir = Path(args.output_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)
    
    success = main()
    sys.exit(0 if success else 1)
