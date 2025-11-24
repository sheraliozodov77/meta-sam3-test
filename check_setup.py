"""
Quick setup script for SAM3 on Windows
Run this to check and install dependencies
"""

import subprocess
import sys
import os

def run_command(cmd):
    """Run a command and return success status"""
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"[OK] {cmd}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] {cmd}")
        print(f"  Error: {e.stderr}")
        return False

def check_python():
    """Check Python version"""
    version = sys.version_info
    print(f"Python: {version.major}.{version.minor}.{version.micro}")
    if version.major == 3 and version.minor >= 8:
        return True
    print("⚠ Need Python 3.8+")
    return False

def check_cuda():
    """Check CUDA"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.version.cuda}")
            return True
        else:
            print("⚠ CUDA not available (will use CPU)")
            return False
    except ImportError:
        print("⚠ PyTorch not installed")
        return False

def main():
    print("=" * 60)
    print("SAM3 Setup Check")
    print("=" * 60)
    
    # Check Python
    if not check_python():
        print("\nPlease install Python 3.8 or higher")
        return
    
    # Check if already installed
    try:
        import sam3
        print("[OK] SAM3 already installed")
    except ImportError:
        print("\nInstalling SAM3 dependencies...")
        print("This may take a few minutes...")
        if not run_command("pip install -e ."):
            print("\nInstallation failed. Try manually:")
            print("  pip install -e .")
            return
    
    # Check PyTorch
    try:
        import torch
        print(f"[OK] PyTorch: {torch.__version__}")
    except ImportError:
        print("\n[WARN] PyTorch not found")
        print("Install with: pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
        return
    
    cuda_ok = check_cuda()
    
    # Check HuggingFace auth
    try:
        from huggingface_hub import whoami
        try:
            user = whoami()
            print(f"[OK] HuggingFace authenticated as: {user.get('name', 'unknown')}")
        except:
            print("[WARN] Not authenticated with HuggingFace")
            print("  Run: huggingface-cli login")
            print("  Request access at: https://huggingface.co/facebook/sam3")
    except ImportError:
        print("[WARN] huggingface_hub not installed")
    
    print("\n" + "=" * 60)
    print("Setup check complete!")
    print("=" * 60)
    print("\nTo run SAM3:")
    print("  python run_sam3.py")
    print("\nOr use the official notebooks:")
    print("  jupyter notebook examples/sam3_image_predictor_example.ipynb")

if __name__ == "__main__":
    main()

