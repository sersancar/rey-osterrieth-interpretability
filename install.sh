#!/bin/bash
# Installation script for Rey-Osterrieth Complex Figure Test Analysis
# This script sets up the complete environment for the analysis pipeline

set -e  # Exit on any error

echo "=============================================="
echo "REY-OSTERRIETH COMPLEX FIGURE TEST ANALYSIS"
echo "Environment Setup and Installation"
echo "=============================================="

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Check if we're in a virtual environment
check_virtual_env() {
    if [[ "$VIRTUAL_ENV" != "" ]]; then
        print_status "Virtual environment detected: $VIRTUAL_ENV"
        return 0
    elif [[ "$CONDA_DEFAULT_ENV" != "" ]]; then
        print_status "Conda environment detected: $CONDA_DEFAULT_ENV"
        return 0
    else
        print_warning "No virtual environment detected"
        print_warning "It's recommended to use a virtual environment"
        read -p "Continue anyway? (y/n): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_error "Installation cancelled"
            exit 1
        fi
        return 1
    fi
}

# Check Python version
check_python_version() {
    print_step "Checking Python version..."
    
    if command -v python3 &> /dev/null; then
        PYTHON_CMD="python3"
    elif command -v python &> /dev/null; then
        PYTHON_CMD="python"
    else
        print_error "Python not found. Please install Python 3.8+ first."
        exit 1
    fi
    
    PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
    MAJOR_VERSION=$(echo $PYTHON_VERSION | cut -d. -f1)
    MINOR_VERSION=$(echo $PYTHON_VERSION | cut -d. -f2)
    
    if [[ $MAJOR_VERSION -eq 3 && $MINOR_VERSION -ge 8 ]]; then
        print_status "Python version $PYTHON_VERSION is compatible"
    else
        print_error "Python 3.8+ is required. Found Python $PYTHON_VERSION"
        exit 1
    fi
}

# Check if CUDA is available
check_cuda() {
    print_step "Checking CUDA availability..."
    
    if command -v nvidia-smi &> /dev/null; then
        print_status "NVIDIA GPU detected:"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1
        USE_CUDA=true
    else
        print_warning "No CUDA-capable GPU detected. Will use CPU."
        USE_CUDA=false
    fi
}

# Install system dependencies
install_system_deps() {
    print_step "Checking system dependencies..."
    
    # Check if we can install packages (Linux)
    if command -v apt-get &> /dev/null; then
        print_status "Detected apt package manager"
        
        # Check for required system packages
        REQUIRED_PACKAGES=("build-essential" "libgl1-mesa-glx" "libglib2.0-0")
        MISSING_PACKAGES=()
        
        for package in "${REQUIRED_PACKAGES[@]}"; do
            if ! dpkg -l | grep -q "^ii  $package "; then
                MISSING_PACKAGES+=("$package")
            fi
        done
        
        if [[ ${#MISSING_PACKAGES[@]} -gt 0 ]]; then
            print_warning "Missing system packages: ${MISSING_PACKAGES[*]}"
            print_warning "You may need to install them manually with:"
            print_warning "sudo apt-get update && sudo apt-get install ${MISSING_PACKAGES[*]}"
        else
            print_status "All required system packages are installed"
        fi
        
    elif command -v yum &> /dev/null; then
        print_status "Detected yum package manager"
        print_warning "Please ensure development tools and OpenGL libraries are installed"
    else
        print_warning "Unknown package manager. Please ensure development tools are available."
    fi
}

# Install Python packages
install_python_packages() {
    print_step "Installing Python packages..."
    
    # Upgrade pip first
    print_status "Upgrading pip..."
    $PYTHON_CMD -m pip install --upgrade pip
    
    # Install packages from requirements.txt
    if [[ -f "requirements.txt" ]]; then
        print_status "Installing packages from requirements.txt..."
        
        # Install PyTorch first (with or without CUDA)
        if [[ $USE_CUDA == true ]]; then
            print_status "Installing PyTorch with CUDA support..."
            $PYTHON_CMD -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        else
            print_status "Installing PyTorch (CPU-only)..."
            $PYTHON_CMD -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        fi
        
        # Install other requirements
        print_status "Installing other dependencies..."
        $PYTHON_CMD -m pip install -r requirements.txt
        
    else
        print_error "requirements.txt not found!"
        print_status "Installing packages manually..."
        
        # Core packages
        CORE_PACKAGES=(
            "numpy>=1.21.0"
            "pandas>=1.3.0"
            "scikit-learn>=1.0.0"
            "matplotlib>=3.5.0"
            "seaborn>=0.11.0"
            "opencv-python>=4.5.0"
            "Pillow>=8.0.0"
            "captum>=0.6.0"
            "optuna>=3.0.0"
            "tqdm>=4.60.0"
            "jupyter>=1.0.0"
        )
        
        for package in "${CORE_PACKAGES[@]}"; do
            print_status "Installing $package..."
            $PYTHON_CMD -m pip install "$package"
        done
    fi
}

# Verify installation
verify_installation() {
    print_step "Verifying installation..."
    
    # Test Python imports
    IMPORT_TESTS=(
        "import torch; print(f'PyTorch: {torch.__version__}')"
        "import torchvision; print(f'Torchvision: {torchvision.__version__}')"
        "import numpy; print(f'NumPy: {numpy.__version__}')"
        "import pandas; print(f'Pandas: {pandas.__version__}')"
        "import sklearn; print(f'Scikit-learn: {sklearn.__version__}')"
        "import cv2; print(f'OpenCV: {cv2.__version__}')"
        "import matplotlib; print(f'Matplotlib: {matplotlib.__version__}')"
        "import captum; print(f'Captum: {captum.__version__}')"
        "import optuna; print(f'Optuna: {optuna.__version__}')"
    )
    
    print_status "Testing package imports..."
    for test in "${IMPORT_TESTS[@]}"; do
        if $PYTHON_CMD -c "$test" 2>/dev/null; then
            echo "  ✓ $(echo "$test" | cut -d';' -f2 | tr -d ' ')"
        else
            echo "  ✗ $(echo "$test" | cut -d' ' -f2)"
        fi
    done
    
    # Test CUDA if available
    if [[ $USE_CUDA == true ]]; then
        print_status "Testing CUDA availability in PyTorch..."
        if $PYTHON_CMD -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}')" 2>/dev/null; then
            print_status "CUDA test successful"
        else
            print_warning "CUDA test failed - will fallback to CPU"
        fi
    fi
}

# Create necessary directories
setup_directories() {
    print_step "Setting up directory structure..."
    
    DIRECTORIES=(
        "data"
        "output"
        "models"
        "analysis"
        "logs"
        "checkpoints"
        "backups"
    )
    
    for dir in "${DIRECTORIES[@]}"; do
        if [[ ! -d "$dir" ]]; then
            mkdir -p "$dir"
            print_status "Created directory: $dir"
        else
            print_status "Directory exists: $dir"
        fi
    done
}

# Test the installation with a simple script
test_installation() {
    print_step "Running installation test..."
    
    cat > test_installation.py << 'EOF'
#!/usr/bin/env python3
"""Test script to verify the installation."""

import sys
import traceback

def test_imports():
    """Test all required imports."""
    try:
        print("Testing imports...")
        
        import torch
        import torchvision
        import numpy as np
        import pandas as pd
        import sklearn
        import cv2
        import matplotlib.pyplot as plt
        import captum
        import optuna
        
        print("✓ All core packages imported successfully")
        
        # Test PyTorch functionality
        x = torch.randn(2, 3)
        y = torch.nn.functional.relu(x)
        print(f"✓ PyTorch basic operations work")
        
        # Test CUDA if available
        if torch.cuda.is_available():
            print(f"✓ CUDA available with {torch.cuda.device_count()} device(s)")
        else:
            print("✓ Running on CPU")
        
        return True
        
    except Exception as e:
        print(f"✗ Import test failed: {e}")
        traceback.print_exc()
        return False

def test_config():
    """Test config loading."""
    try:
        import config
        print("✓ Config module loaded successfully")
        print(f"  Data file: {config.CSV_FILE}")
        print(f"  Output dir: {config.OUTPUT_DIR}")
        return True
    except Exception as e:
        print(f"✗ Config test failed: {e}")
        return False

if __name__ == "__main__":
    print("="*50)
    print("INSTALLATION VERIFICATION TEST")
    print("="*50)
    
    success = True
    success &= test_imports()
    success &= test_config()
    
    if success:
        print("\n✓ Installation verification completed successfully!")
        print("You can now run the analysis pipeline.")
    else:
        print("\n✗ Installation verification failed!")
        print("Please check the error messages above.")
        sys.exit(1)
EOF
    
    if $PYTHON_CMD test_installation.py; then
        print_status "Installation test passed!"
        rm test_installation.py
    else
        print_error "Installation test failed!"
        rm test_installation.py
        return 1
    fi
}

# Main installation process
main() {
    print_step "Starting installation process..."
    
    # Check environment
    check_virtual_env
    check_python_version
    check_cuda
    
    # Install dependencies
    install_system_deps
    install_python_packages
    
    # Setup environment
    setup_directories
    verify_installation
    
    # Test installation
    test_installation
    
    print_step "Installation completed successfully!"
    
    cat << 'EOF'

============================================
INSTALLATION COMPLETE!
============================================

Your Rey-Osterrieth Complex Figure Test Analysis environment is ready.

Next steps:
1. Place your data CSV file in the data/ directory
2. Update config.py with your data file path if needed
3. Run the complete analysis:
   python run_complete_analysis.py

Or run individual components:
- Training: python train_sketch_a_net.py
- Grad-CAM: python grad_cam_analysis.py
- Integrated Gradients: python integrated_gradients_analysis.py
- Occlusion Sensitivity: python occlusion_sensitivity_analysis.py

For help, check the README.md or documentation files.

============================================
EOF
}

# Run main function
main "$@"
