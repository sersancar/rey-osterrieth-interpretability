# SketchANet Ecosystem for Rey-Osterrieth Complex Figure Test Analysis

## Overview

This repository contains a comprehensive machine learning framework for automated scoring of Rey-Osterrieth Complex Figure Test (ROCFT) drawings. The system combines deep learning model training with extensive interpretability analysis to provide both accurate scoring and detailed insights into model decision-making.

## 🎯 Quick Start

### Complete Training Pipeline
```bash
cd /home/ssanchez1669/scripts
source /usr/local/venvs/ml312/bin/activate
python train_sketch_a_net.py
```

### Interpretability Analysis  
```bash
# Run after training completes
python grad_cam_analysis.py           # ~8 minutes
python integrated_gradients_analysis.py  # ~20 minutes
python occlusion_sensitivity_analysis.py # ~46 minutes
```

## 📊 Key Performance
- **Model Performance**: R² = 0.8257 (best CV fold)
- **Dataset**: 528 ROCFT drawings, expert-scored 0-36 range
- **Architecture**: SketchANet v2 with Local Response Normalization
- **Training**: 16-fold stratified cross-validation with hyperparameter optimization

## 🔍 Interpretability Methods
1. **Grad-CAM**: Layer-wise activation analysis across 5 convolutional layers
2. **Integrated Gradients**: Path-based attribution with dual baselines
3. **Occlusion Sensitivity**: Systematic patch occlusion importance mapping

## 📁 Core Components

### Essential Files
- `sketch_a_net_model.py` - Complete model ecosystem (1000+ lines)
- `config.py` - Centralized configuration management (450+ lines)  
- `train_sketch_a_net.py` - Five-phase training pipeline (350+ lines)
- `grad_cam_analysis.py` - Gradient-weighted Class Activation Mapping
- `integrated_gradients_analysis.py` - Path-based attribution analysis
- `occlusion_sensitivity_analysis.py` - Systematic occlusion testing

### Documentation
- **[COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)** - Complete user guide with installation, usage, troubleshooting, and technical details
- **[GITHUB_SETUP.md](GITHUB_SETUP.md)** - Git repository setup instructions

## 🚀 Features

### Training Features
- **Automated Hyperparameter Optimization**: Optuna-based search across 500 trials
- **Multi-GPU Support**: Parallel training across multiple GPUs
- **Robust Cross-Validation**: 16-fold stratified CV for reliable evaluation
- **Best Model Selection**: Automatic selection based on R² performance
- **Comprehensive Logging**: Detailed progress tracking and error handling

### Analysis Features  
- **Quality-Based Analysis**: Results organized by prediction accuracy
- **Comprehensive Statistics**: 50+ metrics and correlation analyses
- **Rich Visualizations**: 100+ plots across all analysis methods
- **Individual Results**: Per-image analysis with detailed metadata
- **Ensemble Analysis**: Cross-image pattern identification

## 📈 Results Structure
```
results/
├── grad_cam_fold4_cv/           # Gradient-weighted analysis
├── integrated_gradients_fold4_cv/  # Path-based attribution  
└── occlusion_sensitivity_fold4_cv/ # Systematic occlusion
    ├── best/worst/median/normal/   # Quality categories
    │   ├── individual_results/     # Per-image analysis
    │   └── visualizations/         # Category-specific plots
    └── overall_analysis/           # Cross-quality summary
```

## 🛠 System Requirements
- **GPU**: CUDA-capable with 4GB+ VRAM
- **RAM**: 16GB+ recommended  
- **Storage**: 20GB+ for models and results
- **OS**: Linux (tested on Ubuntu)

## 📖 Complete Documentation

For detailed installation instructions, configuration options, usage examples, troubleshooting guides, and technical specifications, see:

**[📘 COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)**

This comprehensive guide includes:
- Installation and setup instructions
- Complete API documentation  
- Training pipeline details
- Analysis method explanations
- Configuration options
- Troubleshooting solutions
- Performance benchmarks
- Enhancement history

## 🎓 Academic Use

This framework is designed for research and clinical applications in neuropsychological assessment. The interpretability methods provide insights into which visual features are important for automated ROCFT scoring, supporting both model validation and clinical understanding.

## 📄 License

Academic and research use permitted. See documentation for details.

---

**For complete information, installation instructions, and usage examples, please refer to [COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)**
