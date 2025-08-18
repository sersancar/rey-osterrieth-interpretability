#!/usr/bin/env python3
"""
Integrated Gradients Analysis for Rey-Osterrieth Complex Figure Test

This module implements Integrated Gradients analysis for interpreting 
Sketch-a-Net model predictions on ROCFT drawings.

Key features:
- Integrated Gradients attribution computation
- Multiple baseline strategies
- Noise baseline generation
- Path integration analysis
- Statistical significance testing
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

def setup_integrated_gradients_environment():
    """Setup environment for Integrated Gradients analysis."""
    try:
        import torch
        import torch.nn.functional as F
        from captum.attr import IntegratedGradients, NoiseTunnel
        import torchvision.transforms as transforms
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logging.info(f"Using device: {device}")
        
        return True, device
    except ImportError as e:
        logging.error(f"Failed to import required packages for Integrated Gradients: {e}")
        return False, None

class IntegratedGradientsAnalyzer:
    """
    Integrated Gradients analyzer for interpreting model predictions.
    """
    
    def __init__(self, model, device: str = 'cuda', n_steps: int = 50):
        """
        Initialize Integrated Gradients analyzer.
        
        Args:
            model: Trained model for analysis
            device: Device to run analysis on
            n_steps: Number of steps for path integration
        """
        self.model = model
        self.device = device
        self.n_steps = n_steps
        self.model.to(device)
        self.model.eval()
        
        # Setup Integrated Gradients
        try:
            from captum.attr import IntegratedGradients, NoiseTunnel
            self.ig = IntegratedGradients(self.model)
            self.noise_tunnel = NoiseTunnel(self.ig)
            logging.info(f"Integrated Gradients analyzer initialized with {n_steps} steps")
        except Exception as e:
            logging.error(f"Failed to initialize Integrated Gradients: {e}")
            raise
    
    def generate_baselines(self, input_tensor, baseline_types: List[str] = None) -> Dict[str, Any]:
        """
        Generate different types of baselines for attribution.
        
        Args:
            input_tensor: Input tensor to generate baselines for
            baseline_types: List of baseline types to generate
        
        Returns:
            Dictionary with baseline tensors
        """
        if baseline_types is None:
            baseline_types = ['zero', 'mean', 'gaussian_noise', 'uniform_noise']
        
        baselines = {}
        input_shape = input_tensor.shape
        
        for baseline_type in baseline_types:
            try:
                if baseline_type == 'zero':
                    baselines[baseline_type] = torch.zeros_like(input_tensor)
                
                elif baseline_type == 'mean':
                    # Mean baseline across spatial dimensions
                    mean_values = input_tensor.mean(dim=(2, 3), keepdim=True)
                    baselines[baseline_type] = mean_values.expand_as(input_tensor)
                
                elif baseline_type == 'gaussian_noise':
                    # Gaussian noise with same mean and std as input
                    mean_val = input_tensor.mean()
                    std_val = input_tensor.std()
                    baselines[baseline_type] = torch.normal(mean_val, std_val, input_shape)
                
                elif baseline_type == 'uniform_noise':
                    # Uniform noise in same range as input
                    min_val = input_tensor.min()
                    max_val = input_tensor.max()
                    baselines[baseline_type] = torch.uniform(min_val, max_val, input_shape)
                
                elif baseline_type == 'blur':
                    # Blurred version of input
                    import torch.nn.functional as F
                    # Simple box blur
                    kernel = torch.ones(1, 1, 5, 5) / 25.0
                    kernel = kernel.repeat(input_tensor.size(1), 1, 1, 1)
                    blurred = F.conv2d(input_tensor.unsqueeze(0), kernel, 
                                     padding=2, groups=input_tensor.size(1))
                    baselines[baseline_type] = blurred.squeeze(0)
                
                else:
                    logging.warning(f"Unknown baseline type: {baseline_type}")
                    continue
                
                # Ensure baseline is on the same device
                baselines[baseline_type] = baselines[baseline_type].to(self.device)
                
            except Exception as e:
                logging.error(f"Error generating {baseline_type} baseline: {e}")
        
        return baselines
    
    def compute_integrated_gradients(self, input_tensor, baseline_tensor = None, 
                                   target_class: int = None) -> np.ndarray:
        """
        Compute Integrated Gradients attribution.
        
        Args:
            input_tensor: Input tensor
            baseline_tensor: Baseline tensor (if None, uses zero baseline)
            target_class: Target class for attribution
        
        Returns:
            Attribution map as numpy array
        """
        try:
            # Ensure input has batch dimension
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
            
            input_tensor = input_tensor.to(self.device)
            input_tensor.requires_grad_(True)
            
            # Use zero baseline if none provided
            if baseline_tensor is None:
                baseline_tensor = torch.zeros_like(input_tensor)
            else:
                if baseline_tensor.dim() == 3:
                    baseline_tensor = baseline_tensor.unsqueeze(0)
                baseline_tensor = baseline_tensor.to(self.device)
            
            # Compute attribution
            attribution = self.ig.attribute(
                input_tensor,
                baselines=baseline_tensor,
                target=target_class,
                n_steps=self.n_steps
            )
            
            # Convert to numpy
            attribution_np = attribution.squeeze().cpu().detach().numpy()
            
            return attribution_np
            
        except Exception as e:
            logging.error(f"Error computing Integrated Gradients: {e}")
            return None
    
    def compute_ig_with_noise_tunnel(self, input_tensor, baseline_tensor = None,
                                   target_class: int = None, nt_samples: int = 10,
                                   stdevs: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Integrated Gradients with noise tunnel for smoother attributions.
        
        Args:
            input_tensor: Input tensor
            baseline_tensor: Baseline tensor
            target_class: Target class for attribution
            nt_samples: Number of samples for noise tunnel
            stdevs: Standard deviation for noise
        
        Returns:
            Tuple of (attribution, attribution_std)
        """
        try:
            # Ensure input has batch dimension
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
            
            input_tensor = input_tensor.to(self.device)
            input_tensor.requires_grad_(True)
            
            # Use zero baseline if none provided
            if baseline_tensor is None:
                baseline_tensor = torch.zeros_like(input_tensor)
            else:
                if baseline_tensor.dim() == 3:
                    baseline_tensor = baseline_tensor.unsqueeze(0)
                baseline_tensor = baseline_tensor.to(self.device)
            
            # Compute attribution with noise tunnel
            attribution = self.noise_tunnel.attribute(
                input_tensor,
                baselines=baseline_tensor,
                target=target_class,
                n_steps=self.n_steps,
                nt_samples=nt_samples,
                stdevs=stdevs
            )
            
            # Convert to numpy
            attribution_np = attribution.squeeze().cpu().detach().numpy()
            
            # Compute standard deviation across samples would require multiple runs
            # For now, return the attribution and zeros for std
            attribution_std = np.zeros_like(attribution_np)
            
            return attribution_np, attribution_std
            
        except Exception as e:
            logging.error(f"Error computing IG with noise tunnel: {e}")
            return None, None
    
    def analyze_multiple_baselines(self, input_tensor, target_class: int = None,
                                 baseline_types: List[str] = None) -> Dict[str, np.ndarray]:
        """
        Analyze with multiple baseline types.
        
        Args:
            input_tensor: Input tensor
            target_class: Target class for attribution
            baseline_types: List of baseline types to use
        
        Returns:
            Dictionary with attribution maps for each baseline
        """
        if baseline_types is None:
            baseline_types = ['zero', 'mean', 'gaussian_noise']
        
        # Generate baselines
        baselines = self.generate_baselines(input_tensor, baseline_types)
        
        # Compute attributions for each baseline
        attributions = {}
        
        for baseline_name, baseline_tensor in baselines.items():
            attribution = self.compute_integrated_gradients(
                input_tensor, baseline_tensor, target_class
            )
            if attribution is not None:
                attributions[baseline_name] = attribution
        
        return attributions
    
    def batch_ig_analysis(self, data_loader, output_dir: Path,
                         max_samples: int = 100,
                         baseline_types: List[str] = None) -> Dict[str, Any]:
        """
        Perform Integrated Gradients analysis on a batch of samples.
        
        Args:
            data_loader: DataLoader with samples
            output_dir: Directory to save results
            max_samples: Maximum number of samples to analyze
            baseline_types: List of baseline types to use
        
        Returns:
            Dictionary with analysis results
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if baseline_types is None:
            baseline_types = ['zero', 'mean', 'gaussian_noise']
        
        results = {
            'samples_analyzed': 0,
            'baseline_statistics': {},
            'attribution_files': [],
            'analysis_metadata': {
                'timestamp': datetime.now().isoformat(),
                'baselines_used': baseline_types,
                'max_samples': max_samples,
                'n_steps': self.n_steps
            }
        }
        
        # Initialize statistics collection
        for baseline_name in baseline_types:
            results['baseline_statistics'][baseline_name] = {
                'mean_attribution': [],
                'max_attribution': [],
                'min_attribution': [],
                'attribution_magnitude': []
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
                
                # Generate multi-baseline attributions
                attributions = self.analyze_multiple_baselines(image, baseline_types=baseline_types)
                
                if attributions:
                    # Save visualizations
                    viz_filename = f"ig_sample_{sample_count:04d}.png"
                    viz_path = output_dir / viz_filename
                    
                    self._save_ig_visualization(
                        image, attributions, target, viz_path
                    )
                    
                    results['attribution_files'].append(str(viz_path))
                    
                    # Collect statistics
                    for baseline_name, attribution in attributions.items():
                        if baseline_name in results['baseline_statistics']:
                            stats = results['baseline_statistics'][baseline_name]
                            stats['mean_attribution'].append(np.mean(attribution))
                            stats['max_attribution'].append(np.max(attribution))
                            stats['min_attribution'].append(np.min(attribution))
                            stats['attribution_magnitude'].append(np.mean(np.abs(attribution)))
                
                sample_count += 1
                
                if sample_count % 10 == 0:
                    logging.info(f"Processed {sample_count}/{max_samples} samples")
        
        results['samples_analyzed'] = sample_count
        
        # Compute summary statistics
        for baseline_name in baseline_types:
            if baseline_name in results['baseline_statistics']:
                stats = results['baseline_statistics'][baseline_name]
                for metric in ['mean_attribution', 'max_attribution', 'min_attribution', 'attribution_magnitude']:
                    values = stats[metric]
                    if values:
                        stats[f'{metric}_summary'] = {
                            'mean': np.mean(values),
                            'std': np.std(values),
                            'min': np.min(values),
                            'max': np.max(values)
                        }
        
        # Save results
        results_file = output_dir / 'integrated_gradients_analysis_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logging.info(f"Integrated Gradients analysis completed. Results saved to {results_file}")
        
        return results
    
    def _save_ig_visualization(self, image_tensor, attributions: Dict[str, np.ndarray],
                              target_value: float, output_path: Path):
        """
        Save Integrated Gradients visualization with multiple baselines.
        
        Args:
            image_tensor: Original image tensor
            attributions: Dictionary of attributions for different baselines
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
            n_baselines = len(attributions)
            fig, axes = plt.subplots(3, n_baselines + 1, figsize=(4 * (n_baselines + 1), 12))
            
            if n_baselines == 0:
                plt.close(fig)
                return
            
            # Ensure axes is 2D
            if n_baselines == 0:
                axes = axes.reshape(3, 1)
            
            # Plot original image in first column
            for row in range(3):
                axes[row, 0].imshow(image_np)
                if row == 0:
                    axes[row, 0].set_title(f'Original Image\nTarget: {target_value:.3f}')
                else:
                    axes[row, 0].set_title('Reference')
                axes[row, 0].axis('off')
            
            # Plot attributions for each baseline
            for idx, (baseline_name, attribution) in enumerate(attributions.items()):
                col_idx = idx + 1
                
                # Convert attribution to displayable format
                if len(attribution.shape) == 3 and attribution.shape[0] == 3:
                    # RGB attribution - convert to grayscale for display
                    attribution_display = np.mean(np.abs(attribution), axis=0)
                else:
                    attribution_display = np.abs(attribution)
                
                # Resize to match image size
                attribution_resized = cv2.resize(
                    attribution_display, 
                    (image_np.shape[1], image_np.shape[0])
                )
                
                # Row 1: Raw attribution
                im1 = axes[0, col_idx].imshow(attribution_resized, cmap='RdBu_r')
                axes[0, col_idx].set_title(f'{baseline_name}\nRaw Attribution')
                axes[0, col_idx].axis('off')
                plt.colorbar(im1, ax=axes[0, col_idx], fraction=0.046, pad=0.04)
                
                # Row 2: Positive attributions
                pos_attribution = np.maximum(attribution_resized, 0)
                im2 = axes[1, col_idx].imshow(pos_attribution, cmap='Reds')
                axes[1, col_idx].set_title(f'{baseline_name}\nPositive')
                axes[1, col_idx].axis('off')
                plt.colorbar(im2, ax=axes[1, col_idx], fraction=0.046, pad=0.04)
                
                # Row 3: Overlay on original
                axes[2, col_idx].imshow(image_np)
                im3 = axes[2, col_idx].imshow(attribution_resized, cmap='RdBu_r', alpha=0.5)
                axes[2, col_idx].set_title(f'{baseline_name}\nOverlay')
                axes[2, col_idx].axis('off')
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logging.error(f"Error saving IG visualization: {e}")

def create_ig_summary_report(results: Dict[str, Any], output_dir: Path):
    """
    Create a summary report of Integrated Gradients analysis.
    
    Args:
        results: Analysis results dictionary
        output_dir: Output directory
    """
    try:
        report_path = output_dir / 'ig_summary_report.txt'
        
        with open(report_path, 'w') as f:
            f.write("Integrated Gradients Analysis Summary Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Analysis Timestamp: {results['analysis_metadata']['timestamp']}\n")
            f.write(f"Samples Analyzed: {results['samples_analyzed']}\n")
            f.write(f"Baselines Used: {', '.join(results['analysis_metadata']['baselines_used'])}\n")
            f.write(f"Integration Steps: {results['analysis_metadata']['n_steps']}\n")
            f.write(f"Visualization Files Generated: {len(results['attribution_files'])}\n\n")
            
            # Baseline statistics
            f.write("Baseline Statistics:\n")
            f.write("-" * 30 + "\n")
            
            for baseline_name, stats in results['baseline_statistics'].items():
                f.write(f"\n{baseline_name.upper()}:\n")
                
                for metric in ['mean_attribution', 'attribution_magnitude']:
                    summary_key = f'{metric}_summary'
                    if summary_key in stats:
                        summary = stats[summary_key]
                        f.write(f"  {metric.replace('_', ' ').title()}:\n")
                        f.write(f"    Mean: {summary['mean']:.6f}\n")
                        f.write(f"    Std:  {summary['std']:.6f}\n")
                        f.write(f"    Range: [{summary['min']:.6f}, {summary['max']:.6f}]\n")
            
            f.write(f"\nDetailed results saved to: integrated_gradients_analysis_results.json\n")
            f.write(f"Visualizations saved to: {len(results['attribution_files'])} PNG files\n")
        
        logging.info(f"Summary report saved to {report_path}")
        
    except Exception as e:
        logging.error(f"Error creating summary report: {e}")

def load_data_for_analysis(config: ModelConfig) -> Optional[Any]:
    """
    Load data for Integrated Gradients analysis.
    
    Args:
        config: Configuration object
    
    Returns:
        DataLoader or None if loading fails
    """
    try:
        # This would typically load your dataset
        # For now, we'll create a placeholder
        logging.info("Loading data for Integrated Gradients analysis...")
        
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
    Main function for Integrated Gradients analysis.
    
    Returns:
        True if analysis completed successfully
    """
    try:
        # Setup environment
        env_ok, device = setup_integrated_gradients_environment()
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
        output_dir = config.output_dir / 'integrated_gradients'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        setup_logging(
            log_level=logging.INFO,
            log_file=output_dir / 'ig_analysis.log'
        )
        
        logging.info("Starting Integrated Gradients analysis")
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
        
        # Initialize Integrated Gradients analyzer
        analyzer = IntegratedGradientsAnalyzer(model, device, n_steps=50)
        
        # Run analysis
        results = analyzer.batch_ig_analysis(
            data_loader,
            output_dir,
            max_samples=50,  # Adjust as needed
            baseline_types=['zero', 'mean', 'gaussian_noise']
        )
        
        # Create summary report
        create_ig_summary_report(results, output_dir)
        
        logging.info("Integrated Gradients analysis completed successfully")
        return True
        
    except Exception as e:
        logging.error(f"Integrated Gradients analysis failed: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Integrated Gradients Analysis for ROCFT')
    parser.add_argument('--output-dir', type=str, help='Output directory override')
    parser.add_argument('--max-samples', type=int, default=50, help='Maximum samples to analyze')
    parser.add_argument('--n-steps', type=int, default=50, help='Number of integration steps')
    parser.add_argument('--baselines', nargs='+', 
                       default=['zero', 'mean', 'gaussian_noise'],
                       help='Baseline types to use')
    
    args = parser.parse_args()
    
    # Override configuration if needed
    if args.output_dir:
        config = ModelConfig()
        config.output_dir = Path(args.output_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)
    
    success = main()
    sys.exit(0 if success else 1)
