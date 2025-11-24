"""
SAM3 Box and Point-Based Segmentation Example
Segments objects using bounding boxes or point clicks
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
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results

def setup_model():
    """Initialize SAM3 model"""
    print("Loading SAM3 model...")
    
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
    
    model = build_sam3_image_model(bpe_path=bpe_path)
    processor = Sam3Processor(model, confidence_threshold=0.5)
    
    print("Model loaded successfully!")
    return model, processor

def segment_with_box(image_path, box_xywh, output_dir="outputs"):
    """
    Segment objects using a bounding box prompt
    
    Args:
        image_path: Path to input image
        box_xywh: Bounding box in (x, y, width, height) format
                  Can be a list [x, y, w, h] or torch tensor
        output_dir: Directory to save outputs
    """
    model, processor = setup_model()
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    print(f"\nLoading image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    
    # Process image
    print("Processing image...")
    inference_state = processor.set_image(image)
    
    # Convert box to normalized cxcywh format
    if isinstance(box_xywh, list):
        box_xywh = torch.tensor(box_xywh).view(-1, 4)
    
    box_cxcywh = box_xywh_to_cxcywh(box_xywh)
    norm_box_cxcywh = normalize_bbox(box_cxcywh, width, height).flatten().tolist()
    
    print(f"Box input (xywh): {box_xywh.flatten().tolist()}")
    print(f"Normalized box (cxcywh): {norm_box_cxcywh}")
    
    # Add geometric prompt
    processor.reset_all_prompts(inference_state)
    inference_state = processor.add_geometric_prompt(
        box=norm_box_cxcywh,
        label=True,  # True = positive prompt
        state=inference_state
    )
    
    # Get results from state
    masks = inference_state["masks"]
    boxes = inference_state["boxes"]
    scores = inference_state["scores"]
    
    print(f"\nFound {len(masks)} object(s)")
    
    # Visualize
    print("\nGenerating visualization...")
    image_with_box = draw_box_on_image(image.copy(), box_xywh.flatten().tolist())
    
    output_path = os.path.join(output_dir, f"box_segmentation_{Path(image_path).stem}.png")
    plot_results(image, inference_state)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to: {output_path}")
    
    return {
        "masks": masks,
        "boxes": boxes,
        "scores": scores,
        "num_objects": len(masks)
    }

def segment_with_points(image_path, points, labels, output_dir="outputs"):
    """
    Segment objects using point prompts
    
    Args:
        image_path: Path to input image
        points: List of points in format [[x1, y1], [x2, y2], ...]
        labels: List of labels (1 = positive, 0 = negative)
        output_dir: Directory to save outputs
    """
    model, processor = setup_model()
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    print(f"\nLoading image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    
    # Process image
    print("Processing image...")
    inference_state = processor.set_image(image)
    
    # Convert points to tensor format
    # Format: [batch, num_objects, num_points, 2]
    points_tensor = torch.tensor([points]).unsqueeze(0)  # Shape: [1, 1, N, 2]
    labels_tensor = torch.tensor([labels]).unsqueeze(0)  # Shape: [1, 1, N]
    
    print(f"Points: {points}")
    print(f"Labels: {labels} (1=positive, 0=negative)")
    
    # Note: Point prompts are not directly supported in PCS mode
    # For point-based segmentation, you need to use SAM3 Tracker mode
    # This example shows box-based segmentation instead
    print("[INFO] Point prompts require SAM3 Tracker mode.")
    print("[INFO] Using box approximation from points...")
    
    # Convert points to a bounding box
    points_array = np.array(points)
    x_min, y_min = points_array.min(axis=0)
    x_max, y_max = points_array.max(axis=0)
    width, height = image.size
    
    # Create a box around the points
    box_xywh = torch.tensor([x_min, y_min, x_max - x_min, y_max - y_min]).view(-1, 4)
    box_cxcywh = box_xywh_to_cxcywh(box_xywh)
    norm_box_cxcywh = normalize_bbox(box_cxcywh, width, height).flatten().tolist()
    
    processor.reset_all_prompts(inference_state)
    inference_state = processor.add_geometric_prompt(
        box=norm_box_cxcywh,
        label=True,
        state=inference_state
    )
    
    # Get results from state
    masks = inference_state["masks"]
    boxes = inference_state["boxes"]
    scores = inference_state["scores"]
    
    print(f"\nFound {len(masks)} object(s)")
    
    # Visualize
    print("\nGenerating visualization...")
    output_path = os.path.join(output_dir, f"point_segmentation_{Path(image_path).stem}.png")
    plot_results(image, inference_state)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to: {output_path}")
    
    return {
        "masks": masks,
        "boxes": boxes,
        "scores": scores,
        "num_objects": len(masks)
    }

def main():
    """Main function with examples"""
    print("="*70)
    print("SAM3 Box and Point-Based Segmentation")
    print("="*70)
    
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    test_image = os.path.join(sam3_root, "assets", "images", "test_image.jpg")
    
    if os.path.exists(test_image):
        # Example 1: Box-based segmentation
        print("\nExample 1: Box-based segmentation")
        box_xywh = [480.0, 290.0, 110.0, 360.0]  # [x, y, width, height]
        results = segment_with_box(test_image, box_xywh, output_dir="outputs/box_example")
        print(f"✓ Segmented {results['num_objects']} objects")
        
        # Example 2: Point-based segmentation
        print("\n" + "="*70)
        print("Example 2: Point-based segmentation")
        points = [[500, 375]]  # Single positive point
        labels = [1]  # Positive click
        results = segment_with_points(test_image, points, labels, output_dir="outputs/point_example")
        print(f"✓ Segmented {results['num_objects']} objects")
        
        # Example 3: Multiple points (refinement)
        print("\n" + "="*70)
        print("Example 3: Multiple points for refinement")
        points = [[500, 375], [1125, 625]]  # Two positive points
        labels = [1, 1]  # Both positive
        results = segment_with_points(test_image, points, labels, output_dir="outputs/point_refined")
        print(f"✓ Segmented {results['num_objects']} objects")
    else:
        print(f"\nTest image not found at: {test_image}")
    
    print("\n" + "="*70)
    print("Usage examples:")
    print("  Box: segment_box_point.py <image> box <x> <y> <w> <h>")
    print("  Point: segment_box_point.py <image> point <x1> <y1> [x2] [y2] ...")
    print("="*70)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        prompt_type = sys.argv[2].lower() if len(sys.argv) > 2 else "box"
        
        if prompt_type == "box" and len(sys.argv) >= 7:
            x, y, w, h = map(float, sys.argv[3:7])
            segment_with_box(image_path, [x, y, w, h])
        elif prompt_type == "point" and len(sys.argv) >= 5:
            points = []
            labels = []
            for i in range(3, len(sys.argv), 2):
                if i + 1 < len(sys.argv):
                    points.append([float(sys.argv[i]), float(sys.argv[i+1])])
                    labels.append(1)  # Default to positive
            segment_with_points(image_path, points, labels)
        else:
            main()
    else:
        main()

