"""
SAM3 Windows Setup Script
This script helps you set up SAM3 on Windows with all dependencies.
"""

import subprocess
import sys
import os

def run_command(cmd, check=True):
    """Run a command and return success status"""
    try:
        print(f"\n{'='*60}")
        print(f"Running: {cmd}")
        print('='*60)
        result = subprocess.run(cmd, shell=True, check=check, capture_output=False)
        print(f"[OK] Command completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] Command failed with exit code {e.returncode}")
        return False

def check_python():
    """Check Python version"""
    version = sys.version_info
    print(f"\nPython Version: {version.major}.{version.minor}.{version.micro}")
    if version.major == 3 and version.minor >= 8:
        print("[OK] Python version is compatible (3.8+)")
        return True
    print("[ERROR] Need Python 3.8 or higher")
    print("Download from: https://www.python.org/downloads/")
    return False

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] CUDA available")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  GPU Device: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("[WARN] CUDA not available - will use CPU (slower)")
            return False
    except ImportError:
        print("[WARN] PyTorch not installed yet")
        return None

def install_pytorch():
    """Install PyTorch with CUDA support"""
    print("\n" + "="*60)
    print("Installing PyTorch 2.7.0 with CUDA 12.6")
    print("="*60)
    
    cmd = 'pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126'
    return run_command(cmd)

def install_sam3():
    """Install SAM3 package"""
    print("\n" + "="*60)
    print("Installing SAM3 package")
    print("="*60)
    
    cmd = 'pip install -e .'
    return run_command(cmd)

def install_notebooks():
    """Install notebook dependencies"""
    print("\n" + "="*60)
    print("Installing notebook dependencies")
    print("="*60)
    
    cmd = 'pip install -e ".[notebooks]"'
    return run_command(cmd)

def check_huggingface():
    """Check HuggingFace authentication"""
    try:
        from huggingface_hub import whoami
        try:
            user = whoami()
            print(f"[OK] HuggingFace authenticated as: {user.get('name', 'unknown')}")
            return True
        except Exception as e:
            print("[WARN] Not authenticated with HuggingFace")
            print("\nTo authenticate:")
            print("  1. Get access token from: https://huggingface.co/settings/tokens")
            print("  2. Request access to SAM3: https://huggingface.co/facebook/sam3")
            print("  3. Run: huggingface-cli login")
            print("  4. Enter your token when prompted")
            return False
    except ImportError:
        print("[WARN] huggingface_hub not installed")
        return False

def main():
    print("\n" + "="*70)
    print(" " * 15 + "SAM3 Windows Setup Script")
    print("="*70)
    
    # Step 1: Check Python
    if not check_python():
        return
    
    # Step 2: Install PyTorch
    try:
        import torch
        print(f"\n[OK] PyTorch already installed: {torch.__version__}")
        cuda_status = check_cuda()
    except ImportError:
        print("\n[INFO] PyTorch not found. Installing...")
        if not install_pytorch():
            print("\n[ERROR] Failed to install PyTorch")
            print("Try manually: pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
            return
        check_cuda()
    
    # Step 3: Install SAM3
    try:
        import sam3
        print("\n[OK] SAM3 already installed")
    except ImportError:
        print("\n[INFO] Installing SAM3...")
        if not install_sam3():
            print("\n[ERROR] Failed to install SAM3")
            return
    
    # Step 4: Install notebook dependencies (optional)
    print("\n" + "="*60)
    response = input("Install notebook dependencies? (y/n): ").strip().lower()
    if response == 'y':
        install_notebooks()
    
    # Step 5: Check HuggingFace
    print("\n" + "="*60)
    check_huggingface()
    
    # Final summary
    print("\n" + "="*70)
    print(" " * 20 + "Setup Complete!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Authenticate with HuggingFace:")
    print("     huggingface-cli login")
    print("  2. Request access to SAM3:")
    print("     https://huggingface.co/facebook/sam3")
    print("  3. Run example scripts:")
    print("     python segment_text.py")
    print("     python segment_box.py")
    print("     python segment_video.py")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()

