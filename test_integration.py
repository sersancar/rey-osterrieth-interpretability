# Rey-Osterrieth Complex Figure Test Analysis - Technical Documentation

## Project Overview

This project implements a comprehensive machine learning pipeline for analyzing Rey-Osterrieth Complex Figure Test (ROCFT) drawings using deep learning and interpretability methods. The system automatically scores hand-drawn figures and provides detailed interpretability analysis to understand the model's decision-making process.

### Key Features

- **Automated Scoring**: Deep learning model for automatic ROCFT scoring
- **Cross-Validation Training**: Robust 16-fold cross-validation with hyperparameter optimization
- **Interpretability Analysis**: Three complementary interpretability methods
- **Dynamic Naming**: Automatic file and directory naming based on best model selection
- **Checkpoint Management**: Resumable pipeline with comprehensive state tracking
- **Enhanced Results**: Structured output with detailed analysis summaries

## Architecture Overview

### Core Components

1. **Configuration System** (`config.py`)
   - Centralized configuration management
   - Dynamic naming based on best model selection
   - Auto-detection of optimal trial/fold combinations
   - Environment-specific path management

2. **Neural Network Model** (`sketch_a_net_model.py`)
   - Sketch-a-Net architecture optimized for hand-drawn figures
   - Custom dataset handling for ROCFT images
   - Training utilities with early stopping and validation
   - Model persistence and loading utilities

3. **Training Pipeline** (`train_sketch_a_net.py`)
   - Optuna-based hyperparameter optimization
   - Multi-GPU parallel training support
   - Cross-validation with stratified splits
   - Comprehensive logging and progress tracking

4. **Utility Functions** (`utils.py`)
   - Data loading and preprocessing
   - Cross-validation setup
   - Prediction generation
   - Image processing utilities

5. **Checkpoint Management** (`checkpoint_manager.py`)
   - Pipeline state persistence
   - Resumable training and analysis
   - Progress tracking and validation
   - Backup and recovery functionality

6. **Main Orchestrator** (`run_complete_analysis.py`)
   - Complete pipeline coordination
   - Phase-by-phase execution
   - Error handling and recovery
   - Enhanced results compilation

### Interpretability Methods

1. **Grad-CAM Analysis** (`grad_cam_analysis.py`)
   - Gradient-weighted Class Activation Mapping
   - Visual attention analysis
   - Heatmap overlays on original images
   - Quality-based sample selection

2. **Integrated Gradients** (`integrated_gradients_analysis.py`)
   - Pixel-level importance attribution
   - Baseline-to-input path integration
   - Theoretical foundation for attribution
   - Quantitative attribution metrics

3. **Occlusion Sensitivity** (`occlusion_sensitivity_analysis.py`)
   - Regional importance through systematic occlusion
   - Direct interpretability via prediction perturbation
   - Sliding window sensitivity analysis
   - Spatial pattern analysis

## Dynamic Naming System

The project implements a sophisticated dynamic naming system that automatically adjusts file and directory names based on the best-performing model:

### Auto-Detection Process

1. **Performance Monitoring**: During cross-validation, the system tracks validation scores for each fold/trial combination
2. **Best Model Selection**: Automatically identifies the fold and trial with the highest validation score
3. **Configuration Update**: Updates all file paths and directory names to reflect the best model
4. **Consistent Naming**: Ensures all outputs use the same `fold{X}_trial_{Y}` naming convention

### Example Naming Pattern

```
Best model: fold4_trial_0 (correlation: 0.8234)

Generated files:
- models/fold4_trial_0_model.pth
- models/fold4_trial_0_params.json
- predictions_20250115_143022.csv
- analysis/grad_cam/gradcam_sample_0001.png
- analysis/integrated_gradients/ig_sample_0001.png
- analysis/occlusion_sensitivity/occlusion_sample_0001.png
```

## Installation and Setup

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended, CPU fallback available)
- 8GB+ RAM
- 5GB+ disk space

### Quick Installation

```bash
# Clone or download the repository
cd /path/to/scripts

# Run the installation script
./install.sh

# The script will:
# - Check Python version and environment
# - Install PyTorch with appropriate CUDA support
# - Install all required dependencies
# - Set up directory structure
# - Verify installation
```

### Manual Installation

```bash
# Create virtual environment
python -m venv rocf_env
source rocf_env/bin/activate  # Linux/Mac
# or
rocf_env\Scripts\activate     # Windows

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Create directories
mkdir -p data output models analysis logs checkpoints backups
```

## Configuration

### Data Setup

1. **Prepare your CSV file** with columns:
   - `image_path`: Path to ROCFT image files
   - `score`: Numerical score for each drawing

2. **Update `config.py`**:
   ```python
   CSV_FILE = Path("data/your_data.csv")
   ```

3. **Verify data structure**:
   ```
   data/
   ├── your_data.csv
   ├── images/
   │   ├── drawing_001.jpg
   │   ├── drawing_002.jpg
   │   └── ...
   ```

### Configuration Options

Key parameters in `config.py`:

```python
# Cross-validation settings
N_SPLITS = 16          # Number of CV folds
N_TRIALS = 100         # Optuna trials per fold
RANDOM_STATE = 42      # Reproducibility seed

# Training parameters
BATCH_SIZE = 32        # Training batch size
MAX_EPOCHS = 100       # Maximum training epochs
LEARNING_RATE = 0.001  # Initial learning rate

# Model parameters
INPUT_SIZE = (224, 224)  # Input image size
NUM_CLASSES = 1          # Regression output

# Analysis parameters
ANALYSIS_SAMPLE_SIZE = 50  # Samples per interpretability method
```

## Usage Guide

### Complete Pipeline

Run the entire analysis pipeline:

```bash
python run_complete_analysis.py
```

This executes all phases:
1. **Training Phase**: Cross-validation with hyperparameter optimization
2. **Prediction Phase**: Generate predictions using best model
3. **Interpretability Phase**: Run all three interpretability methods
4. **Results Phase**: Compile enhanced results summary

### Individual Components

Run specific components:

```bash
# Training only
python train_sketch_a_net.py

# Interpretability analysis (requires trained model)
python grad_cam_analysis.py
python integrated_gradients_analysis.py
python occlusion_sensitivity_analysis.py
```

### Resumable Execution

The pipeline supports resumable execution:

```bash
# If interrupted, simply re-run - it will resume from the last checkpoint
python run_complete_analysis.py
```

## Output Structure

The system generates a comprehensive output structure:

```
output_YYYYMMDD_HHMMSS/
├── models/
│   ├── fold4_trial_0_model.pth        # Best model weights
│   ├── fold4_trial_0_params.json      # Best model parameters
│   └── training_logs/                 # Detailed training logs
├── analysis/
│   ├── grad_cam/
│   │   ├── gradcam_sample_0001.png    # Individual visualizations
│   │   ├── gradcam_analysis_results.csv
│   │   ├── gradcam_summary.json
│   │   └── GRADCAM_ANALYSIS_REPORT.txt
│   ├── integrated_gradients/
│   │   ├── ig_sample_0001.png
│   │   ├── integrated_gradients_analysis_results.csv
│   │   ├── integrated_gradients_summary.json
│   │   └── INTEGRATED_GRADIENTS_ANALYSIS_REPORT.txt
│   └── occlusion_sensitivity/
│       ├── occlusion_sample_0001.png
│       ├── occlusion_sensitivity_analysis_results.csv
│       ├── occlusion_sensitivity_summary.json
│       └── OCCLUSION_SENSITIVITY_ANALYSIS_REPORT.txt
├── predictions_YYYYMMDD_HHMMSS.csv    # Model predictions
├── analysis_results_YYYYMMDD_HHMMSS.json  # Enhanced results summary
├── ANALYSIS_SUMMARY_YYYYMMDD_HHMMSS.txt   # Human-readable summary
├── checkpoints/                       # Pipeline checkpoints
└── logs/                             # Detailed execution logs
```

## Results Interpretation

### Performance Metrics

The system provides comprehensive performance evaluation:

- **Correlation**: Pearson correlation between predicted and actual scores
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **Quality Categories**: Performance breakdown by prediction quality

### Interpretability Analysis

#### Grad-CAM
- **Heatmaps**: Show regions the model focuses on
- **Activation Areas**: Quantify spatial attention concentration
- **Quality Analysis**: Compare attention patterns across performance levels

#### Integrated Gradients
- **Attribution Maps**: Pixel-level importance scores
- **Positive/Negative Contributions**: Feature importance direction
- **Sparsity Metrics**: Concentration of important features

#### Occlusion Sensitivity
- **Sensitivity Maps**: Regional importance through occlusion
- **Quadrant Analysis**: Spatial distribution of sensitivity
- **Perturbation Effects**: Direct measurement of feature importance

## Advanced Features

### Multi-GPU Training

The system supports multi-GPU parallel training:

```python
# Automatic GPU detection and utilization
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_PARALLEL = torch.cuda.device_count() > 1

# Multiprocessing configuration
mp.set_start_method('spawn', force=True)  # CUDA compatibility
```

### Checkpoint Management

Comprehensive checkpoint system:

```python
# Create checkpoint manager
checkpoint_manager = create_checkpoint_manager(output_dir, experiment_name)

# Save progress
checkpoint_manager.save_checkpoint('training_phase', training_data)

# Resume from checkpoint
if checkpoint_manager.is_step_completed('training_phase'):
    print("Training already completed, skipping...")
```

### Error Handling and Recovery

Robust error handling with automatic recovery:

- **Graceful Degradation**: Continue pipeline even if some analyses fail
- **Detailed Logging**: Comprehensive error reporting and debugging
- **State Validation**: Verify checkpoint integrity before resuming
- **Backup System**: Automatic backup creation and restoration

## Performance Optimization

### Memory Management

- **Batch Processing**: Process interpretability samples in batches
- **GPU Memory Monitoring**: Automatic memory cleanup
- **Lazy Loading**: Load data only when needed

### Computational Efficiency

- **Parallel Processing**: Multi-GPU training support
- **Optimized Sampling**: Adaptive sample selection for interpretability
- **Efficient Checkpointing**: Minimal overhead state persistence

### Storage Optimization

- **Compression**: Efficient model and data storage
- **Cleanup**: Automatic removal of temporary files
- **Selective Outputs**: Configurable output verbosity

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size in config.py
   BATCH_SIZE = 16  # or lower
   ```

2. **Missing Dependencies**
   ```bash
   # Re-run installation
   ./install.sh
   
   # Or install manually
   pip install -r requirements.txt
   ```

3. **Data Loading Errors**
   ```python
   # Verify data paths in config.py
   CSV_FILE = Path("data/your_data.csv")
   
   # Check CSV format
   # Required columns: image_path, score
   ```

4. **Checkpoint Corruption**
   ```bash
   # Remove corrupt checkpoints
   rm -rf output/checkpoints/
   
   # Restart analysis
   python run_complete_analysis.py
   ```

### Debug Mode

Enable detailed debugging:

```python
# In config.py
DEBUG = True
LOG_LEVEL = logging.DEBUG

# Run with verbose output
python run_complete_analysis.py --verbose
```

## Contributing

### Code Structure

The codebase follows these principles:

- **Modular Design**: Each component is self-contained
- **Clear Interfaces**: Well-defined function signatures
- **Comprehensive Logging**: Detailed execution tracking
- **Error Handling**: Graceful failure and recovery

### Adding New Features

1. **New Interpretability Method**:
   - Create new analysis script following the pattern
   - Implement in `run_complete_analysis.py`
   - Add configuration options in `config.py`

2. **Model Architecture Changes**:
   - Modify `sketch_a_net_model.py`
   - Update parameter ranges in `train_sketch_a_net.py`
   - Test with existing pipeline

3. **Configuration Extensions**:
   - Add parameters to `config.py`
   - Update auto-detection logic if needed
   - Maintain backward compatibility

## Citation and License

If you use this code in your research, please cite:

```bibtex
@software{rocf_analysis_2025,
  title={Rey-Osterrieth Complex Figure Test Analysis Pipeline},
  author={Research Team},
  year={2025},
  url={https://github.com/your-repo/rocf-analysis}
}
```

## Support and Contact

For questions, issues, or contributions:

1. **GitHub Issues**: Report bugs and feature requests
2. **Documentation**: Check this comprehensive guide
3. **Code Comments**: Detailed inline documentation available

---

*This documentation covers the complete functionality of the Rey-Osterrieth Complex Figure Test Analysis pipeline. For the most up-to-date information, please refer to the code comments and configuration files.*
