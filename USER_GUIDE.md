# SAM3 User Guide

Complete guide for setting up and using SAM3 on Windows.

## Quick Start

### 1. Setup (5 minutes)
```bash
python scripts/setup_windows.py
huggingface-cli login
```

### 2. Test Installation
```bash
python scripts/segment_text.py assets/images/test_image.jpg "shoe"
```

### 3. Launch Web Interface
```bash
python sam3_gradio_app.py
```

## Setup Guide

### Prerequisites
- Python 3.8+ (3.12 recommended)
- CUDA-compatible GPU with CUDA 12.6+ (recommended)
- Windows 10/11
- Git

### Installation Steps

**Option 1: Automated Setup**
```bash
python scripts/setup_windows.py
```

**Option 2: Manual Setup**
```bash
# Install PyTorch with CUDA
pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# Install SAM3
pip install -e .

# Install notebook dependencies (optional)
pip install -e ".[notebooks]"
```

### HuggingFace Authentication
1. Create account: https://huggingface.co/join
2. Request access: https://huggingface.co/facebook/sam3
3. Generate token: https://huggingface.co/settings/tokens
4. Login: `huggingface-cli login`

## Usage

### Web Interface (Recommended)

**Launch:**
```bash
python sam3_gradio_app.py
```
Opens at: http://localhost:7860

**Features:**
- 📝 Text Segmentation - Natural language prompts
- 📦 Box Segmentation - Bounding box coordinates
- 🎬 Video Segmentation - Track objects in videos
- 📚 Batch Processing - Process multiple images
- ℹ️ Model Info - System information

**Usage:**
1. Upload image/video
2. Enter prompt or coordinates
3. Adjust confidence threshold (default: 0.5)
4. Click "Segment" or "Process"

### Command Line Interface

**Text Segmentation:**
```bash
python run_sam3.py text image.jpg "person"
```

**Box Segmentation:**
```bash
python run_sam3.py box image.jpg 100 100 200 200
```

**Video Segmentation:**
```bash
python run_sam3.py video video.mp4 "person"
```

**Batch Processing:**
```bash
python run_sam3.py batch img1.jpg img2.jpg "car"
```

### Direct Script Usage

**Text:**
```bash
python scripts/segment_text.py image.jpg "person"
```

**Box/Point:**
```bash
python scripts/segment_box_point.py image.jpg box 100 100 200 200
```

**Video:**
```bash
python scripts/segment_video.py video.mp4 "person"
```

**Batch:**
```bash
python scripts/segment_batch_export.py img1.jpg img2.jpg "car"
```

## Project Structure

```
sam3/
├── sam3_gradio_app.py      # Gradio web interface
├── run_gradio.py           # Gradio launcher
├── run_sam3.py             # Main CLI tool
├── scripts/                # Segmentation scripts
│   ├── segment_text.py
│   ├── segment_box_point.py
│   ├── segment_video.py
│   ├── segment_batch_export.py
│   ├── setup_windows.py
│   └── install_pytorch_cuda.py
└── outputs/                # Results directory
```

## Tips

**Text Prompts:**
- ✅ "person in red shirt", "red car", "dog"
- ❌ "thing", "stuff", very long descriptions

**Confidence Threshold:**
- Low (0.1-0.3): More detections, may include false positives
- Medium (0.4-0.6): Balanced (default: 0.5)
- High (0.7-0.9): Fewer but more confident detections

**Performance:**
- GPU acceleration automatic if CUDA available
- First model load: ~30-60 seconds (downloads model)
- Subsequent uses: Instant (cached)

## Troubleshooting

**CUDA Not Available:**
- Check GPU drivers: `nvidia-smi`
- Install PyTorch CUDA: `python scripts/install_pytorch_cuda.py`

**HuggingFace Issues:**
- Request access: https://huggingface.co/facebook/sam3
- Login: `huggingface-cli login`
- Check: `huggingface-cli whoami`

**Out of Memory:**
- Process images one at a time
- Reduce batch size
- Use smaller images

**Port Already in Use:**
- Change port in `sam3_gradio_app.py`: `server_port=7861`

## Output Formats

Results saved to `outputs/`:
- Visualizations: `outputs/*.png`
- Individual masks: `outputs/masks_*/`
- JSON results: `outputs/*_results.json`
- COCO format: `outputs/*_coco.json`

## Resources

- GitHub: https://github.com/facebookresearch/sam3
- HuggingFace: https://huggingface.co/facebook/sam3
- Paper: https://ai.meta.com/research/publications/sam3/
- Blog: https://ai.meta.com/blog/sam3-segment-anything-model-3/

