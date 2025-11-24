"""
Install PyTorch with CUDA support for Windows
This script will install the correct PyTorch version with CUDA 12.6
"""

import subprocess
import sys

def main():
    print("="*70)
    print("Installing PyTorch 2.7.0 with CUDA 12.6 support")
    print("="*70)
    print("\nThis will uninstall the current PyTorch and install the CUDA version.")
    print("Press Ctrl+C to cancel, or Enter to continue...")
    
    try:
        input()
    except KeyboardInterrupt:
        print("\nCancelled.")
        return
    
    # Uninstall existing PyTorch packages
    print("\nUninstalling existing PyTorch packages...")
    packages = ["torch", "torchvision", "torchaudio"]
    for package in packages:
        try:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", package, "-y"], 
                         check=False, capture_output=True)
        except:
            pass
    
    # Install PyTorch with CUDA 12.6
    print("\nInstalling PyTorch 2.7.0 with CUDA 12.6...")
    cmd = [
        sys.executable, "-m", "pip", "install",
        "torch==2.7.0", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu126"
    ]
    
    result = subprocess.run(cmd, check=False)
    
    if result.returncode == 0:
        print("\n" + "="*70)
        print("PyTorch installed successfully!")
        print("="*70)
        
        # Verify installation
        print("\nVerifying CUDA support...")
        try:
            import torch
            print(f"PyTorch version: {torch.__version__}")
            print(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"CUDA version: {torch.version.cuda}")
                print(f"GPU: {torch.cuda.get_device_name(0)}")
            else:
                print("\n[WARNING] CUDA is not available.")
                print("This might be because:")
                print("  1. CUDA drivers are not installed")
                print("  2. GPU drivers need to be updated")
                print("  3. PyTorch CUDA build doesn't match your system")
        except Exception as e:
            print(f"Error verifying installation: {e}")
    else:
        print("\n" + "="*70)
        print("Installation failed!")
        print("="*70)
        print("\nTry manually:")
        print("pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")

if __name__ == "__main__":
    main()

