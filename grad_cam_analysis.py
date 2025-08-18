#!/usr/bin/env python3
"""
Grad-CAM Analysis for Rey-Osterrieth Complex Figure Test

This module implements Gradient-weighted Class Activation Mapping (Grad-CAM)
for interpreting Sketch-a-Net model predictions on ROCFT drawings.

Key features:
- Grad-CAM visualization generation
- Multi-layer analysis support
- Batch processing capabilities
- High-resolution heatmap generation
- Statistical analysis of activation patterns
- Comparative visualization tools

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
import warnings
warnings.filterwarnings('ignore')

# Add the script directory to Python path
sys.path.append(str(Path(__file__).parent))

# Import configuration
from config import ModelConfig, setup_logging, auto_detect_best_model

def setup_gradcam_environment():
    """Setup environment for Grad-CAM analysis."""
    try:
        import torch
        import torch.nn.functional as F
        from captum.attr import GradCam
        import torchvision.transforms as transforms
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logging.info(f"Using device: {device}")
        
        return True, device
    except ImportError as e:
        logging.error(f"Failed to import required packages for Grad-CAM: {e}")
        return False, None

class GradCAMAnalyzer:
    """
    Grad-CAM analyzer for interpreting model predictions.
    """
    
    def __init__(self, model, device: str = 'cuda', target_layers: List[str] = None):
        """
        Initialize Grad-CAM analyzer.
        
        Args:
            model: Trained model for analysis
            device: Device to run analysis on
            target_layers: List of layer names to analyze
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        # Default target layers for Sketch-a-Net
        if target_layers is None:
            self.target_layers = ['stage3', 'stage4', 'stage5']
        else:
            self.target_layers = target_layers
        
        # Setup Grad-CAM for each layer
        self.gradcam_analyzers = {}
        for layer_name in self.target_layers:
            try:
                layer = self._get_layer_by_name(layer_name)
                if layer is not None:
                    from captum.attr import GradCam
                    self.gradcam_analyzers[layer_name] = GradCam(self.model, layer)
                    logging.info(f"Grad-CAM analyzer setup for layer: {layer_name}")
            except Exception as e:
                logging.warning(f"Could not setup Grad-CAM for layer {layer_name}: {e}")
    
    def _get_layer_by_name(self, layer_name: str):
        """Get layer by name from the model."""
        try:
            return getattr(self.model, layer_name)
        except AttributeError:
            logging.warning(f"Layer {layer_name} not found in model")
            return None
    
    def generate_gradcam(self, input_tensor, target_class: int = None, 
                        layer_name: str = 'stage5') -> np.ndarray:
        """
        Generate Grad-CAM for a single input.
        
        Args:
            input_tensor: Input tensor (C, H, W)
            target_class: Target class for attribution (None for regression)
            layer_name: Target layer name
        
        Returns:
            Grad-CAM heatmap as numpy array
        """
        if layer_name not in self.gradcam_analyzers:
            logging.error(f"Grad-CAM analyzer not available for layer: {layer_name}")
            return None
        
        try:
            # Ensure input has batch dimension
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
            
            input_tensor = input_tensor.to(self.device)
            input_tensor.requires_grad_(True)
            
            # Generate attribution
            gradcam = self.gradcam_analyzers[layer_name]
            attribution = gradcam.attribute(input_tensor, target=target_class)
            
            # Convert to numpy and normalize
            heatmap = attribution.squeeze().cpu().detach().numpy()
            
            # Normalize to [0, 1]
            if heatmap.max() > heatmap.min():
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
            
            return heatmap
            
        except Exception as e:
            logging.error(f"Error generating Grad-CAM: {e}")
            return None
    
    def generate_multilayer_gradcam(self, input_tensor, target_class: int = None) -> Dict[str, np.ndarray]:
        """
        Generate Grad-CAM for multiple layers.
        
        Args:
            input_tensor: Input tensor
            target_class: Target class for attribution
        
        Returns:
            Dictionary with layer names as keys and heatmaps as values
        """
        results = {}
        
        for layer_name in self.target_layers:
            heatmap = self.generate_gradcam(input_tensor, target_class, layer_name)
            if heatmap is not None:
                results[layer_name] = heatmap
        
        return results
    
    def batch_gradcam_analysis(self, data_loader, output_dir: Path, 
                              max_samples: int = 100) -> Dict[str, Any]:
        """
        Perform Grad-CAM analysis on a batch of samples.
        
        Args:
            data_loader: DataLoader with samples
            output_dir: Directory to save results
            max_samples: Maximum number of samples to analyze
        
        Returns:
            Dictionary with analysis results
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {
            'samples_analyzed': 0,
            'layer_statistics': {},
            'heatmap_files': [],
            'analysis_metadata': {
                'timestamp': datetime.now().isoformat(),
                'layers_analyzed': self.target_layers,
                'max_samples': max_samples
            }
        }
        
        # Initialize statistics collection
        for layer_name in self.target_layers:
            results['layer_statistics'][layer_name] = {
                'mean_activation': [],
                'max_activation': [],
                'activation_variance': []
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
                
                # Generate multi-layer Grad-CAM
                multilayer_heatmaps = self.generate_multilayer_gradcam(image)
                
                if multilayer_heatmaps:
                    # Save visualizations
                    viz_filename = f"gradcam_sample_{sample_count:04d}.png"
                    viz_path = output_dir / viz_filename
                    
                    self._save_gradcam_visualization(
                        image, multilayer_heatmaps, target, viz_path
                    )
                    
                    results['heatmap_files'].append(str(viz_path))
                    
                    # Collect statistics
                    for layer_name, heatmap in multilayer_heatmaps.items():
                        stats = results['layer_statistics'][layer_name]
                        stats['mean_activation'].append(np.mean(heatmap))
                        stats['max_activation'].append(np.max(heatmap))
                        stats['activation_variance'].append(np.var(heatmap))
                
                sample_count += 1
                
                if sample_count % 10 == 0:
                    logging.info(f"Processed {sample_count}/{max_samples} samples")
        
        results['samples_analyzed'] = sample_count
        
        # Compute summary statistics
        for layer_name in self.target_layers:
            if layer_name in results['layer_statistics']:
                stats = results['layer_statistics'][layer_name]
                for metric in ['mean_activation', 'max_activation', 'activation_variance']:
                    values = stats[metric]
                    if values:
                        stats[f'{metric}_summary'] = {
                            'mean': np.mean(values),
                            'std': np.std(values),
                            'min': np.min(values),
                            'max': np.max(values)
                        }
        
        # Save results
        results_file = output_dir / 'gradcam_analysis_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logging.info(f"Grad-CAM analysis completed. Results saved to {results_file}")
        
        return results
    
    def _save_gradcam_visualization(self, image_tensor, heatmaps: Dict[str, np.ndarray], 
                                  target_value: float, output_path: Path):
        """
        Save Grad-CAM visualization with multiple layers.
        
        Args:
            image_tensor: Original image tensor
            heatmaps: Dictionary of heatmaps for different layers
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
            n_layers = len(heatmaps)
            fig, axes = plt.subplots(2, n_layers + 1, figsize=(4 * (n_layers + 1), 8))
            
            if n_layers == 0:
                plt.close(fig)
                return
            
            # Ensure axes is 2D
            if n_layers == 0:
                axes = axes.reshape(2, 1)
            
            # Plot original image
            axes[0, 0].imshow(image_np)
            axes[0, 0].set_title(f'Original Image\nTarget: {target_value:.3f}')
            axes[0, 0].axis('off')
            
            axes[1, 0].imshow(image_np)
            axes[1, 0].set_title('Reference')
            axes[1, 0].axis('off')
            
            # Plot heatmaps for each layer
            for idx, (layer_name, heatmap) in enumerate(heatmaps.items()):
                col_idx = idx + 1
                
                # Resize heatmap to match image size
                heatmap_resized = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
                
                # Top row: heatmap only
                im1 = axes[0, col_idx].imshow(heatmap_resized, cmap='jet', alpha=0.8)
                axes[0, col_idx].set_title(f'{layer_name}\nHeatmap')
                axes[0, col_idx].axis('off')
                plt.colorbar(im1, ax=axes[0, col_idx], fraction=0.046, pad=0.04)
                
                # Bottom row: overlay
                axes[1, col_idx].imshow(image_np)
                im2 = axes[1, col_idx].imshow(heatmap_resized, cmap='jet', alpha=0.5)
                axes[1, col_idx].set_title(f'{layer_name}\nOverlay')
                axes[1, col_idx].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logging.error(f"Error saving Grad-CAM visualization: {e}")

def create_gradcam_summary_report(results: Dict[str, Any], output_dir: Path):
    """
    Create a summary report of Grad-CAM analysis.
    
    Args:
        results: Analysis results dictionary
        output_dir: Output directory
    """
    try:
        report_path = output_dir / 'gradcam_summary_report.txt'
        
        with open(report_path, 'w') as f:
            f.write("Grad-CAM Analysis Summary Report\n")
            f.write("=" * 40 + "\n\n")
            
            f.write(f"Analysis Timestamp: {results['analysis_metadata']['timestamp']}\n")
            f.write(f"Samples Analyzed: {results['samples_analyzed']}\n")
            f.write(f"Layers Analyzed: {', '.join(results['analysis_metadata']['layers_analyzed'])}\n")
            f.write(f"Visualization Files Generated: {len(results['heatmap_files'])}\n\n")
            
            # Layer statistics
            f.write("Layer Statistics:\n")
            f.write("-" * 20 + "\n")
            
            for layer_name, stats in results['layer_statistics'].items():
                f.write(f"\n{layer_name}:\n")
                
                for metric in ['mean_activation', 'max_activation', 'activation_variance']:
                    summary_key = f'{metric}_summary'
                    if summary_key in stats:
                        summary = stats[summary_key]
                        f.write(f"  {metric}:\n")
                        f.write(f"    Mean: {summary['mean']:.4f}\n")
                        f.write(f"    Std:  {summary['std']:.4f}\n")
                        f.write(f"    Range: [{summary['min']:.4f}, {summary['max']:.4f}]\n")
            
            f.write(f"\nDetailed results saved to: gradcam_analysis_results.json\n")
            f.write(f"Visualizations saved to: {len(results['heatmap_files'])} PNG files\n")
        
        logging.info(f"Summary report saved to {report_path}")
        
    except Exception as e:
        logging.error(f"Error creating summary report: {e}")

def load_data_for_analysis(config: ModelConfig) -> Optional[Any]:
    """
    Load data for Grad-CAM analysis.
    
    Args:
        config: Configuration object
    
    Returns:
        DataLoader or None if loading fails
    """
    try:
        # This would typically load your dataset
        # For now, we'll create a placeholder
        logging.info("Loading data for Grad-CAM analysis...")
        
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
    Main function for Grad-CAM analysis.
    
    Returns:
        True if analysis completed successfully
    """
    try:
        # Setup environment
        env_ok, device = setup_gradcam_environment()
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
        output_dir = config.output_dir / 'grad_cam'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        setup_logging(
            log_level=logging.INFO,
            log_file=output_dir / 'gradcam_analysis.log'
        )
        
        logging.info("Starting Grad-CAM analysis")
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
        
        # Initialize Grad-CAM analyzer
        analyzer = GradCAMAnalyzer(model, device)
        
        # Run analysis
        results = analyzer.batch_gradcam_analysis(
            data_loader, 
            output_dir,
            max_samples=50  # Adjust as needed
        )
        
        # Create summary report
        create_gradcam_summary_report(results, output_dir)
        
        logging.info("Grad-CAM analysis completed successfully")
        return True
        
    except Exception as e:
        logging.error(f"Grad-CAM analysis failed: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Grad-CAM Analysis for ROCFT')
    parser.add_argument('--output-dir', type=str, help='Output directory override')
    parser.add_argument('--max-samples', type=int, default=50, help='Maximum samples to analyze')
    parser.add_argument('--layers', nargs='+', default=['stage3', 'stage4', 'stage5'],
                       help='Target layers for analysis')
    
    args = parser.parse_args()
    
    # Override configuration if needed
    if args.output_dir:
        config = ModelConfig()
        config.output_dir = Path(args.output_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)
    
    success = main()
    sys.exit(0 if success else 1)
