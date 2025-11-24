"""
Quick launcher for SAM3 Gradio App
"""

import subprocess
import sys
import os

def main():
    print("="*70)
    print("Starting SAM3 Gradio Interface...")
    print("="*70)
    print("\nThe interface will open in your browser.")
    print("If it doesn't open automatically, go to: http://localhost:7860")
    print("\nPress Ctrl+C to stop the server.\n")
    
    script_path = os.path.join(os.path.dirname(__file__), "sam3_gradio_app.py")
    
    try:
        subprocess.run([sys.executable, script_path], check=True)
    except KeyboardInterrupt:
        print("\n\nServer stopped.")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    main()

