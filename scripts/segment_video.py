"""
SAM3 Video Segmentation Example
Segments and tracks objects in videos using text prompts
"""

import os
import torch
from pathlib import Path
import json

# Import SAM3
from sam3.model_builder import build_sam3_video_predictor

def setup_video_predictor():
    """Initialize SAM3 video predictor"""
    print("Loading SAM3 video model...")
    
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    video_predictor = build_sam3_video_predictor()
    print("Video model loaded successfully!")
    return video_predictor

def segment_video(video_path, text_prompt, output_dir="outputs", frame_index=0):
    """
    Segment and track objects in a video using a text prompt
    
    Args:
        video_path: Path to video file (MP4) or folder of JPEG frames
        text_prompt: Text description (e.g., "person", "car")
        output_dir: Directory to save outputs
        frame_index: Frame index to add the prompt (default: 0)
    """
    video_predictor = setup_video_predictor()
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nLoading video: {video_path}")
    
    # Start a session
    print("Starting video session...")
    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=video_path,
        )
    )
    
    session_id = response["session_id"]
    print(f"Session ID: {session_id}")
    
    # Add text prompt
    print(f"Adding text prompt: '{text_prompt}' at frame {frame_index}")
    response = video_predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=frame_index,
            text=text_prompt,
        )
    )
    
    # Get outputs
    outputs = response["outputs"]
    
    print(f"\nProcessed video session")
    print(f"Number of frames: {len(outputs) if isinstance(outputs, dict) else 'N/A'}")
    
    # Save results
    results_path = os.path.join(output_dir, f"video_results_{Path(video_path).stem}.json")
    
    # Convert outputs to serializable format
    serializable_outputs = {}
    if isinstance(outputs, dict):
        for frame_idx, frame_output in outputs.items():
            serializable_outputs[str(frame_idx)] = {
                "object_ids": frame_output.get("object_ids", []).tolist() if hasattr(frame_output.get("object_ids", []), 'tolist') else frame_output.get("object_ids", []),
                "scores": frame_output.get("scores", []).tolist() if hasattr(frame_output.get("scores", []), 'tolist') else frame_output.get("scores", []),
                "boxes": frame_output.get("boxes", []).tolist() if hasattr(frame_output.get("boxes", []), 'tolist') else frame_output.get("boxes", []),
                "num_objects": len(frame_output.get("object_ids", []))
            }
    
    with open(results_path, 'w') as f:
        json.dump({
            "video_path": video_path,
            "text_prompt": text_prompt,
            "frame_index": frame_index,
            "outputs": serializable_outputs
        }, f, indent=2)
    
    print(f"Saved results to: {results_path}")
    
    return outputs

def main():
    """Main function with example usage"""
    print("="*70)
    print("SAM3 Video Segmentation")
    print("="*70)
    
    # Check for test video
    sam3_root = os.path.join(os.path.dirname(__file__), "..")
    test_video = os.path.join(sam3_root, "assets", "videos", "bedroom.mp4")
    
    if os.path.exists(test_video):
        print(f"\nExample: Using test video")
        results = segment_video(
            test_video, 
            "person", 
            output_dir="outputs/video_example",
            frame_index=0
        )
        print(f"✓ Video segmentation complete")
    else:
        print(f"\nTest video not found at: {test_video}")
        print("Video can be:")
        print("  - MP4 file: path/to/video.mp4")
        print("  - Folder of JPEG frames: path/to/frames/")
    
    print("\n" + "="*70)
    print("Usage:")
    print("  python segment_video.py <video_path> <text_prompt> [frame_index]")
    print("\nExample:")
    print("  python segment_video.py my_video.mp4 person 0")
    print("="*70)
    
    # Command line usage
    import sys
    if len(sys.argv) >= 3:
        video_path = sys.argv[1]
        text_prompt = sys.argv[2]
        frame_index = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        
        if os.path.exists(video_path):
            results = segment_video(video_path, text_prompt, frame_index=frame_index)
            print(f"\n✓ Successfully processed video")
        else:
            print(f"\n[ERROR] Video not found: {video_path}")

if __name__ == "__main__":
    main()

