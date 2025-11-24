"""
SAM3 Text-Based Segmentation Example
Segments objects in images using text prompts (e.g., "person", "car", "dog")
"""

import os
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import SAM3
import sam3
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results

def setup_model():
    """Initialize SAM3 model"""
    print("Loading SAM3 model...")
    
    # Enable TF32 for better performance on Ampere GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Get BPE tokenizer path
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
    
    # Build model
    model = build_sam3_image_model(bpe_path=bpe_path)
    processor = Sam3Processor(model, confidence_threshold=0.5)
    
    print("Model loaded successfully!")
    return model, processor

def segment_with_text(image_path, text_prompt, output_dir="outputs"):
    """
    Segment objects in an image using a text prompt
    
    Args:
        image_path: Path to input image
        text_prompt: Text description (e.g., "person", "car", "dog")
        output_dir: Directory to save outputs
    """
    # Setup
    model, processor = setup_model()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    print(f"\nLoading image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    
    # Process image
    print("Processing image...")
    inference_state = processor.set_image(image)
    
    # Set text prompt
    print(f"Segmenting objects matching: '{text_prompt}'")
    processor.reset_all_prompts(inference_state)
    inference_state = processor.set_text_prompt(prompt=text_prompt, state=inference_state)
    
    # Get results from state
    masks = inference_state["masks"]
    boxes = inference_state["boxes"]
    scores = inference_state["scores"]
    
    print(f"\nFound {len(masks)} object(s)")
    print(f"Confidence scores: {scores.tolist()}")
    
    # Visualize results
    print("\nGenerating visualization...")
    output_path = os.path.join(output_dir, f"text_segmentation_{Path(image_path).stem}.png")
    plot_results(image, inference_state)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to: {output_path}")
    
    # Save individual masks
    masks_dir = os.path.join(output_dir, f"masks_{Path(image_path).stem}")
    os.makedirs(masks_dir, exist_ok=True)
    
    for i, (mask, score) in enumerate(zip(masks, scores)):
        # Handle mask shape - remove extra dimensions if present
        mask_np = mask.cpu().numpy()
        if mask_np.ndim > 2:
            # Squeeze out singleton dimensions
            mask_np = mask_np.squeeze()
        # Ensure 2D array
        if mask_np.ndim == 2:
            mask_np = (mask_np.astype(np.uint8) * 255)
            mask_img = Image.fromarray(mask_np, mode='L')
            mask_path = os.path.join(masks_dir, f"mask_{i:03d}_score_{score:.3f}.png")
            mask_img.save(mask_path)
        else:
            print(f"Warning: Skipping mask {i} - unexpected shape: {mask_np.shape}")
    
    print(f"Saved {len(masks)} masks to: {masks_dir}")
    
    return {
        "masks": masks,
        "boxes": boxes,
        "scores": scores,
        "num_objects": len(masks)
    }

def main():
    """Main function with example usage"""
    print("="*70)
    print("SAM3 Text-Based Segmentation")
    print("="*70)
    
    # Example 1: Use test image from assets
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    test_image = os.path.join(sam3_root, "assets", "images", "test_image.jpg")
    
    if os.path.exists(test_image):
        print(f"\nExample 1: Using test image")
        results = segment_with_text(test_image, "shoe", output_dir="outputs/text_shoe")
        print(f"[OK] Segmented {results['num_objects']} objects")
    else:
        print(f"\nTest image not found at: {test_image}")
    
    # Example 2: Custom image (if provided)
    print("\n" + "="*70)
    print("To segment your own image:")
    print("  python segment_text.py <image_path> <text_prompt>")
    print("\nExample:")
    print("  python segment_text.py my_image.jpg person")
    print("="*70)
    
    # If command line arguments provided
    import sys
    if len(sys.argv) >= 3:
        image_path = sys.argv[1]
        text_prompt = sys.argv[2]
        if os.path.exists(image_path):
            results = segment_with_text(image_path, text_prompt)
            print(f"\n[OK] Successfully segmented {results['num_objects']} objects")
        else:
            print(f"\n[ERROR] Image not found: {image_path}")

if __name__ == "__main__":
    main()

