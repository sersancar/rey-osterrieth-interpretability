# Rey-Osterrieth Complex Figure Test - Standalone Analysis Tool

**🚀 A completely auton## 📊 Dataset Information

This work uses the **ROCFD528** dataset, a benchmark collection of Rey-Osterrieth Complex Figure Test drawings for automated scoring research.

**Dataset Access**: Available at [https://edatos.consorciomadrono.es/dataverse/rey](https://edatos.consorciomadrono.es/dataverse/rey) tool for analyzing Rey-Osterrieth Complex Figure Test (ROCFT) drawings**

## 🎯 Overview

This is a **standalone research tool** that performs end-to-end analysis of ROCFT drawings without requiring any manual configuration. Simply point it to your data directory and it will:

1. **Automatically optimize** hyperparameters (500 trials)
2. **Train models** using 16-fold cross-validation  
3. **Select the best model** based on CV performance
4. **Generate predictions** for all test images
5. **Perform complete interpretability analysis** (Grad-CAM, Integrated Gradients, Occlusion Sensitivity)
6. **Create publication-ready results** in organized directories

## ✨ Key Features

- **Zero Configuration**: Automatically detects environment and creates needed directories
- **Full Automation**: Complete pipeline from data to interpretability results
- **Enhanced SketchANet v2**: State-of-the-art CNN architecture optimized for sketch analysis
- **Intelligent Execution**: Auto-selects best CV model and proceeds with interpretability
- **Comprehensive Analysis**: Three complementary interpretability methods
- **Publication Ready**: Generates organized results with detailed statistics and visualizations

## 🚀 Quick Start (Standalone Mode)

### One-Command Complete Analysis
```bash
# Clone the repository and run complete analysis
git clone https://github.com/your-username/rey-osterrieth-interpretability.git
cd rey-osterrieth-interpretability
pip install -r requirements.txt

# Run complete analysis (full pipeline)
python run_complete_analysis.py --data-dir /path/to/your/rocfd528_data

# Or run quick test (reduced trials for testing)
python run_complete_analysis.py --data-dir ./sample_data --quick-test

# Specify GPU selection for multi-GPU systems
python run_complete_analysis.py --data-dir ./data --gpu 0,3
python run_complete_analysis.py --data-dir ./data --gpu 1 --quick-test
```

### GPU Selection Options
```bash
# Use all available GPUs (default)
python run_complete_analysis.py --data-dir ./data

# Use specific GPUs (recommended for multi-GPU systems)
python run_complete_analysis.py --data-dir ./data --gpu 0,3    # Use GPUs 0 and 3
python run_complete_analysis.py --data-dir ./data --gpu 1      # Use only GPU 1
python run_complete_analysis.py --data-dir ./data --gpu 2,1,0  # Use GPUs 2, 1, and 0
```

**That's it!** The tool will:
- ✅ Validate your environment and GPU selection
- ✅ Create `models/` and `results/` directories automatically
- ✅ Run 500 hyperparameter optimization trials
- ✅ Train 16 cross-validation models
- ✅ Select the best performing model
- ✅ Generate predictions for interpretability
- ✅ Perform complete interpretability analysis
- ✅ Create publication-ready results and visualizations

### Expected Runtime
- **Quick Test**: ~1 hour (5 trials, 10 epochs)
- **Full Analysis**: ~48-72 hours (500 trials, full training + interpretability)

## 🏗️ Data Requirements

Your data directory must contain:
```
your_data_directory/
├── rocfd528_information.csv    # Metadata with scores
└── *.png                      # ROCFT drawing images
```

**Dataset**: Use the ROCFD528 benchmark dataset available at [edatos.consorciomadrono.es](https://edatos.consorciomadrono.es/dataverse/rey)

## ✅ What You Get

### Automated Results Structure (Created Dynamically)
When you run the tool, it automatically creates:
```
your_project_directory/
├── data/                                # ✅ Included - ROCFD528 dataset
├── models/                              # 🔄 Auto-created - Trained models
│   ├── enhanced2_cv_fold_X_trial_Y.pth  #     CV models  
│   └── best_cv_model.pth                #     Selected best model
├── results/                             # 🔄 Auto-created - Analysis results
│   ├── predictions_fold_X_cv_model.csv  #     Model predictions
│   ├── grad_cam_fold_X_cv/              #     Grad-CAM analysis
│   ├── integrated_gradients_fold_X_cv/  #     Attribution analysis
│   └── occlusion_sensitivity_fold_X_cv/ #     Occlusion analysis
└── logs/                                # 🔄 Auto-created - Execution logs
    └── complete_analysis_YYYYMMDD_HHMMSS.log
```

### Performance Benchmarks
- **Model Performance**: R² = 0.8257 (achieved on ROCFD528)
- **Dataset Coverage**: 528 ROCFT drawings, expert-scored 0-36 range
- **Architecture**: Enhanced SketchANet v2 with Local Response Normalization
- **Validation**: 16-fold stratified cross-validation

## 📊 Dataset Information
Before running the full pipeline, test integration:
```bash
python test_integration.py  # ~30 seconds validation
```
- **Model Performance**: R² = 0.8257 (best CV fold)
- **Dataset**: ROCFD528 - 528 ROCFT drawings, expert-scored 0-36 range
- **Architecture**: SketchANet v2 with Local Response Normalization
- **Training**: 16-fold stratified cross-validation with hyperparameter optimization

## � Key Performance
- **Model Performance**: R² = 0.8257 (best CV fold)
- **Dataset**: ROCFD528 - 528 ROCFT drawings, expert-scored 0-36 range
- **Architecture**: SketchANet v2 with Local Response Normalization
- **Training**: 16-fold stratified cross-validation with hyperparameter optimization

This work uses the **ROCFD528** dataset, a benchmark collection of Rey-Osterrieth Complex Figure Test drawings for automated scoring research.

**Dataset Access**: Available at [https://edatos.consorciomadrono.es/dataverse/rey](https://edatos.consorciomadrono.es/dataverse/rey)

**Citation**: 
Guerrero-Martín J, Díaz-Mardomingo MDC, García-Herranz S, Martínez-Tomás R, Rincón M. A benchmark for Rey-Osterrieth complex figure test automatic scoring. *Heliyon*. 2024 Oct 29;10(21):e39883. doi: [10.1016/j.heliyon.2024.e39883](https://doi.org/10.1016/j.heliyon.2024.e39883). PMID: 39553666; PMCID: PMC11566690.

## 🔍 Interpretability Methods
1. **Grad-CAM**: Layer-wise activation analysis across 5 convolutional layers
2. **Integrated Gradients**: Path-based attribution with dual baselines
3. **Occlusion Sensitivity**: Systematic patch occlusion importance mapping

## 📁 Core Components

### Standalone Tool
- `run_complete_analysis.py` - **Main entry point** - Complete autonomous analysis tool
- `sketch_a_net_model.py` - Enhanced SketchANet v2 architecture and training utilities (1400+ lines)
- `config.py` - Centralized configuration management (auto-updated by tool)
- `train_sketch_a_net.py` - Integrated 6-phase training pipeline
- `requirements.txt` - All dependencies for easy installation

### Analysis Modules
- `grad_cam_analysis.py` - Gradient-weighted Class Activation Mapping
- `integrated_gradients_analysis.py` - Path-based attribution analysis  
- `occlusion_sensitivity_analysis.py` - Systematic occlusion testing

### Documentation
- **[DOCUMENTATION.md](DOCUMENTATION.md)** - Complete technical documentation

## 🚀 Standalone Features

### Autonomous Operation
- **Zero Configuration**: Automatically detects environment, creates directories, updates paths
- **Intelligent Execution**: Auto-selects best CV model and proceeds with analysis
- **Robust Error Handling**: Graceful failure recovery with detailed diagnostics
- **Progress Monitoring**: Real-time feedback on long-running processes
- **Environment Validation**: Checks dependencies, CUDA availability, data integrity

### Advanced Training Pipeline
- **Automated Hyperparameter Optimization**: Optuna-based search across 500 trials
- **Multi-GPU Support**: Parallel training across available GPUs
- **Robust Cross-Validation**: 16-fold stratified CV for reliable evaluation
- **Best Model Selection**: Automatic selection based on R² performance
- **Integrated Prediction Generation**: Seamless preparation for interpretability analysis

### Comprehensive Analysis
- **Quality-Based Analysis**: Results organized by prediction accuracy (best/worst/median/normal)
- **Rich Visualizations**: 100+ plots across all analysis methods
- **Individual Results**: Per-image analysis with detailed metadata
- **Cross-Method Insights**: Comparative analysis across interpretability methods
- **Publication-Ready Output**: Organized results with comprehensive statistics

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

**[📘 DOCUMENTATION.md](DOCUMENTATION.md)**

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

This framework is designed for research and clinical applications in neuropsychological assessment using the ROCFD528 benchmark dataset. The interpretability methods provide insights into which visual features are important for automated ROCFT scoring, supporting both model validation and clinical understanding.

**If you use the ROCFD528 dataset, please cite**:
- Guerrero-Martín J, Díaz-Mardomingo MDC, García-Herranz S, Martínez-Tomás R, Rincón M. A benchmark for Rey-Osterrieth complex figure test automatic scoring. *Heliyon*. 2024 Oct 29;10(21):e39883. doi: 10.1016/j.heliyon.2024.e39883.

## 📄 License

Academic and research use permitted. See documentation for details.

---

**For complete information, installation instructions, and usage examples, please refer to [DOCUMENTATION.md](DOCUMENTATION.md)**
