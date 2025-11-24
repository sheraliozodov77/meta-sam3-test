"""
SAM3 Batch Processing and Export Script
Processes multiple images and exports results in various formats
"""

import os
import torch
from PIL import Image
import numpy as np
import json
from pathlib import Path
from typing import List, Dict
import cv2

# Import SAM3
import sam3
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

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

def export_mask_png(mask, output_path):
    """Export mask as PNG image"""
    mask_np = mask.cpu().numpy().astype(np.uint8) * 255
    mask_img = Image.fromarray(mask_np)
    mask_img.save(output_path)

def export_mask_rle(mask):
    """Convert mask to RLE (Run-Length Encoding) format"""
    mask_np = mask.cpu().numpy().astype(np.uint8)
    h, w = mask_np.shape
    
    # Flatten mask
    flat = mask_np.flatten()
    
    # Find runs
    runs = []
    current_run = 0
    current_value = flat[0]
    
    for value in flat:
        if value == current_value:
            current_run += 1
        else:
            runs.append(current_run)
            current_run = 1
            current_value = value
    
    runs.append(current_run)
    
    return {
        "size": [h, w],
        "counts": runs
    }

def export_coco_format(image_path, masks, boxes, scores, image_id=1):
    """Export results in COCO format"""
    image = Image.open(image_path)
    width, height = image.size
    
    annotations = []
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        # Convert mask to RLE
        rle = export_mask_rle(mask)
        
        # Convert box from xyxy to xywh
        x1, y1, x2, y2 = box.tolist()
        box_xywh = [x1, y1, x2 - x1, y2 - y1]
        
        annotation = {
            "id": i + 1,
            "image_id": image_id,
            "category_id": 1,  # Single category
            "segmentation": rle,
            "area": int(mask.sum().item()),
            "bbox": box_xywh,
            "iscrowd": 0,
            "score": float(score.item())
        }
        annotations.append(annotation)
    
    coco_format = {
        "images": [{
            "id": image_id,
            "width": width,
            "height": height,
            "file_name": os.path.basename(image_path)
        }],
        "annotations": annotations,
        "categories": [{
            "id": 1,
            "name": "object",
            "supercategory": "none"
        }]
    }
    
    return coco_format

def export_json_format(image_path, masks, boxes, scores):
    """Export results as JSON"""
    results = {
        "image_path": image_path,
        "num_objects": len(masks),
        "objects": []
    }
    
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        obj_data = {
            "id": i,
            "score": float(score.item()),
            "bbox": box.tolist(),
            "mask_area": int(mask.sum().item()),
            "mask_shape": list(mask.shape)
        }
        results["objects"].append(obj_data)
    
    return results

def process_batch(image_paths: List[str], text_prompt: str, output_dir: str = "outputs/batch"):
    """
    Process multiple images with the same text prompt
    
    Args:
        image_paths: List of image paths
        text_prompt: Text prompt to use for all images
        output_dir: Output directory
    """
    model, processor = setup_model()
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    
    for idx, image_path in enumerate(image_paths):
        print(f"\n[{idx+1}/{len(image_paths)}] Processing: {image_path}")
        
        if not os.path.exists(image_path):
            print(f"  [SKIP] Image not found")
            continue
        
        # Load and process image
        image = Image.open(image_path).convert("RGB")
        inference_state = processor.set_image(image)
        
        # Set text prompt
        processor.reset_all_prompts(inference_state)
        inference_state = processor.set_text_prompt(prompt=text_prompt, state=inference_state)
        
        # Get outputs from state
        masks = inference_state["masks"]
        boxes = inference_state["boxes"]
        scores = inference_state["scores"]
        
        print(f"  Found {len(masks)} object(s)")
        
        # Save individual masks
        image_stem = Path(image_path).stem
        masks_dir = os.path.join(output_dir, f"{image_stem}_masks")
        os.makedirs(masks_dir, exist_ok=True)
        
        for i, (mask, score) in enumerate(zip(masks, scores)):
            mask_path = os.path.join(masks_dir, f"mask_{i:03d}_score_{score:.3f}.png")
            export_mask_png(mask, mask_path)
        
        # Export formats
        # 1. JSON format
        json_data = export_json_format(image_path, masks, boxes, scores)
        json_path = os.path.join(output_dir, f"{image_stem}_results.json")
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        # 2. COCO format
        coco_data = export_coco_format(image_path, masks, boxes, scores, image_id=idx+1)
        coco_path = os.path.join(output_dir, f"{image_stem}_coco.json")
        with open(coco_path, 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        all_results.append({
            "image_path": image_path,
            "num_objects": len(masks),
            "masks_dir": masks_dir,
            "json_path": json_path,
            "coco_path": coco_path
        })
    
    # Save summary
    summary_path = os.path.join(output_dir, "batch_summary.json")
    with open(summary_path, 'w') as f:
        json.dump({
            "text_prompt": text_prompt,
            "total_images": len(image_paths),
            "processed_images": len(all_results),
            "results": all_results
        }, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Batch processing complete!")
    print(f"Processed {len(all_results)}/{len(image_paths)} images")
    print(f"Results saved to: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"{'='*70}")
    
    return all_results

def main():
    """Main function"""
    print("="*70)
    print("SAM3 Batch Processing and Export")
    print("="*70)
    
    # Example: Process test images
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    test_images_dir = os.path.join(sam3_root, "assets", "images")
    
    if os.path.exists(test_images_dir):
        image_paths = [
            os.path.join(test_images_dir, f) 
            for f in os.listdir(test_images_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        if image_paths:
            print(f"\nFound {len(image_paths)} test image(s)")
            results = process_batch(
                image_paths[:2],  # Process first 2 images as example
                text_prompt="object",
                output_dir="outputs/batch_example"
            )
        else:
            print("\nNo images found in test directory")
    else:
        print(f"\nTest images directory not found")
    
    print("\n" + "="*70)
    print("Usage:")
    print("  python segment_batch_export.py <image1> <image2> ... <text_prompt>")
    print("\nExample:")
    print("  python segment_batch_export.py img1.jpg img2.jpg img3.jpg person")
    print("="*70)
    
    # Command line usage
    import sys
    if len(sys.argv) >= 3:
        # Last argument is text prompt, rest are image paths
        text_prompt = sys.argv[-1]
        image_paths = sys.argv[1:-1]
        
        results = process_batch(image_paths, text_prompt)
        print(f"\n✓ Batch processing complete!")

if __name__ == "__main__":
    main()

