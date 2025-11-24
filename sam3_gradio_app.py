"""
SAM3 Gradio Interface
A comprehensive web interface for testing SAM3 with all input formats
"""

import os
import torch
import gradio as gr
import numpy as np
from PIL import Image
import tempfile
from pathlib import Path
import json

# Import SAM3
import sam3
from sam3.model_builder import build_sam3_image_model, build_sam3_video_predictor
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Global variables for model caching
image_model = None
image_processor = None
video_predictor = None

def load_image_model():
    """Load SAM3 image model (cached)"""
    global image_model, image_processor
    if image_model is None:
        print("Loading SAM3 image model...")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
        
        image_model = build_sam3_image_model(bpe_path=bpe_path)
        image_processor = Sam3Processor(image_model, confidence_threshold=0.5)
        print("Image model loaded!")
    return image_model, image_processor

def load_video_model():
    """Load SAM3 video model (cached)"""
    global video_predictor
    if video_predictor is None:
        print("Loading SAM3 video model...")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        video_predictor = build_sam3_video_predictor()
        print("Video model loaded!")
    return video_predictor

def segment_text(image, text_prompt, confidence_threshold):
    """Text-based segmentation"""
    if image is None:
        return None, "Please upload an image"
    if not text_prompt or text_prompt.strip() == "":
        return None, "Please enter a text prompt"
    
    try:
        model, processor = load_image_model()
        processor.confidence_threshold = confidence_threshold
        
        # Process image
        inference_state = processor.set_image(image)
        
        # Set text prompt
        processor.reset_all_prompts(inference_state)
        inference_state = processor.set_text_prompt(prompt=text_prompt.strip(), state=inference_state)
        
        # Get results
        masks = inference_state["masks"]
        boxes = inference_state["boxes"]
        scores = inference_state["scores"]
        
        # Create visualization
        plot_results(image, inference_state)
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        plt.savefig(temp_file.name, dpi=150, bbox_inches='tight')
        plt.close('all')  # Close all figures
        
        result_text = f"Found {len(masks)} object(s)\n"
        result_text += f"Confidence scores: {[f'{s:.3f}' for s in scores.tolist()]}"
        
        return temp_file.name, result_text
    except Exception as e:
        return None, f"Error: {str(e)}"

def segment_box(image, x, y, w, h, confidence_threshold):
    """Box-based segmentation"""
    if image is None:
        return None, "Please upload an image"
    
    try:
        model, processor = load_image_model()
        processor.confidence_threshold = confidence_threshold
        
        width, height = image.size
        
        # Process image
        inference_state = processor.set_image(image)
        
        # Convert box to normalized cxcywh format
        box_xywh = torch.tensor([[float(x), float(y), float(w), float(h)]])
        box_cxcywh = box_xywh_to_cxcywh(box_xywh)
        norm_box_cxcywh = normalize_bbox(box_cxcywh, width, height).flatten().tolist()
        
        # Add geometric prompt
        processor.reset_all_prompts(inference_state)
        inference_state = processor.add_geometric_prompt(
            box=norm_box_cxcywh,
            label=True,
            state=inference_state
        )
        
        # Get results
        masks = inference_state["masks"]
        boxes = inference_state["boxes"]
        scores = inference_state["scores"]
        
        # Create visualization
        plot_results(image, inference_state)
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        plt.savefig(temp_file.name, dpi=150, bbox_inches='tight')
        plt.close('all')  # Close all figures
        
        result_text = f"Found {len(masks)} object(s)\n"
        result_text += f"Confidence scores: {[f'{s:.3f}' for s in scores.tolist()]}"
        
        return temp_file.name, result_text
    except Exception as e:
        return None, f"Error: {str(e)}"

def segment_video(video_file, text_prompt, frame_index, confidence_threshold):
    """Video segmentation"""
    if video_file is None:
        return None, "Please upload a video"
    if not text_prompt or text_prompt.strip() == "":
        return None, "Please enter a text prompt"
    
    try:
        predictor = load_video_model()
        
        # Start session
        response = predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=video_file.name,
            )
        )
        
        session_id = response["session_id"]
        
        # Add text prompt
        response = predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=int(frame_index),
                text=text_prompt.strip(),
            )
        )
        
        outputs = response["outputs"]
        
        # Create summary
        result_text = f"Video processed successfully!\n"
        result_text += f"Session ID: {session_id}\n"
        result_text += f"Prompt: {text_prompt}\n"
        result_text += f"Frame index: {frame_index}\n"
        
        if isinstance(outputs, dict):
            result_text += f"Frames processed: {len(outputs)}\n"
            # Get first frame results
            if 0 in outputs:
                frame_0 = outputs[0]
                num_objects = len(frame_0.get("object_ids", []))
                result_text += f"Objects detected in first frame: {num_objects}\n"
        
        # Return video file path (could be enhanced to show annotated video)
        return video_file.name, result_text
    except Exception as e:
        return None, f"Error: {str(e)}"

def segment_batch(image_files, text_prompt, confidence_threshold):
    """Batch processing"""
    if image_files is None or len(image_files) == 0:
        return None, "Please upload at least one image"
    if not text_prompt or text_prompt.strip() == "":
        return None, "Please enter a text prompt"
    
    try:
        model, processor = load_image_model()
        processor.confidence_threshold = confidence_threshold
        
        results = []
        result_text = f"Processing {len(image_files)} image(s)...\n\n"
        
        for idx, image_file in enumerate(image_files):
            try:
                image = Image.open(image_file.name).convert("RGB")
                
                # Process image
                inference_state = processor.set_image(image)
                
                # Set text prompt
                processor.reset_all_prompts(inference_state)
                inference_state = processor.set_text_prompt(
                    prompt=text_prompt.strip(), 
                    state=inference_state
                )
                
                # Get results
                masks = inference_state["masks"]
                scores = inference_state["scores"]
                
                # Create visualization
                plot_results(image, inference_state)
                
                # Save to temporary file
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                plt.savefig(temp_file.name, dpi=150, bbox_inches='tight')
                plt.close('all')  # Close all figures
                
                results.append(temp_file.name)
                result_text += f"Image {idx+1}: Found {len(masks)} object(s), scores: {[f'{s:.3f}' for s in scores.tolist()[:3]]}...\n"
            except Exception as e:
                result_text += f"Image {idx+1}: Error - {str(e)}\n"
        
        return results, result_text
    except Exception as e:
        return None, f"Error: {str(e)}"

def get_model_info():
    """Get model information"""
    try:
        import torch
        info = f"PyTorch: {torch.__version__}\n"
        info += f"CUDA Available: {torch.cuda.is_available()}\n"
        if torch.cuda.is_available():
            info += f"CUDA Version: {torch.version.cuda}\n"
            info += f"GPU: {torch.cuda.get_device_name(0)}\n"
        info += f"\nImage Model: {'Loaded' if image_model is not None else 'Not loaded'}\n"
        info += f"Video Model: {'Loaded' if video_predictor is not None else 'Not loaded'}"
        return info
    except Exception as e:
        return f"Error getting info: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="SAM3 Segmentation Interface", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎯 SAM3 Segmentation Interface
    
    **Segment Anything Model 3** - A unified foundation model for promptable segmentation
    
    Test SAM3 with different input formats: text prompts, bounding boxes, video tracking, and batch processing.
    """)
    
    with gr.Tabs():
        # Tab 1: Text-based Segmentation
        with gr.Tab("📝 Text Segmentation"):
            gr.Markdown("### Segment objects using natural language descriptions")
            with gr.Row():
                with gr.Column():
                    text_image_input = gr.Image(label="Upload Image", type="pil")
                    text_prompt_input = gr.Textbox(
                        label="Text Prompt",
                        placeholder='e.g., "person", "car", "dog", "shoe"',
                        value="shoe"
                    )
                    text_confidence = gr.Slider(
                        label="Confidence Threshold",
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.05
                    )
                    text_button = gr.Button("Segment", variant="primary")
                
                with gr.Column():
                    text_output_image = gr.Image(label="Segmentation Result")
                    text_output_text = gr.Textbox(label="Results", lines=5)
            
            text_button.click(
                segment_text,
                inputs=[text_image_input, text_prompt_input, text_confidence],
                outputs=[text_output_image, text_output_text]
            )
            
            gr.Examples(
                examples=[
                    [os.path.join("assets", "images", "test_image.jpg"), "shoe"],
                    [os.path.join("assets", "images", "test_image.jpg"), "kids"],
                ],
                inputs=[text_image_input, text_prompt_input]
            )
        
        # Tab 2: Box-based Segmentation
        with gr.Tab("📦 Box Segmentation"):
            gr.Markdown("### Segment objects using bounding box coordinates")
            with gr.Row():
                with gr.Column():
                    box_image_input = gr.Image(label="Upload Image", type="pil")
                    with gr.Row():
                        box_x = gr.Number(label="X", value=480)
                        box_y = gr.Number(label="Y", value=290)
                    with gr.Row():
                        box_w = gr.Number(label="Width", value=110)
                        box_h = gr.Number(label="Height", value=360)
                    box_confidence = gr.Slider(
                        label="Confidence Threshold",
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.05
                    )
                    box_button = gr.Button("Segment", variant="primary")
                
                with gr.Column():
                    box_output_image = gr.Image(label="Segmentation Result")
                    box_output_text = gr.Textbox(label="Results", lines=5)
            
            box_button.click(
                segment_box,
                inputs=[box_image_input, box_x, box_y, box_w, box_h, box_confidence],
                outputs=[box_output_image, box_output_text]
            )
        
        # Tab 3: Video Segmentation
        with gr.Tab("🎬 Video Segmentation"):
            gr.Markdown("### Track objects across video frames")
            with gr.Row():
                with gr.Column():
                    video_input = gr.File(
                        label="Upload Video",
                        file_types=[".mp4", ".avi", ".mov"]
                    )
                    video_text_prompt = gr.Textbox(
                        label="Text Prompt",
                        placeholder='e.g., "person", "car"',
                        value="person"
                    )
                    video_frame_index = gr.Number(
                        label="Frame Index for Prompt",
                        value=0,
                        precision=0
                    )
                    video_confidence = gr.Slider(
                        label="Confidence Threshold",
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.05
                    )
                    video_button = gr.Button("Process Video", variant="primary")
                
                with gr.Column():
                    video_output = gr.Video(label="Video Result")
                    video_output_text = gr.Textbox(label="Results", lines=10)
            
            video_button.click(
                segment_video,
                inputs=[video_input, video_text_prompt, video_frame_index, video_confidence],
                outputs=[video_output, video_output_text]
            )
        
        # Tab 4: Batch Processing
        with gr.Tab("📚 Batch Processing"):
            gr.Markdown("### Process multiple images at once")
            with gr.Row():
                with gr.Column():
                    batch_images_input = gr.File(
                        label="Upload Images",
                        file_count="multiple",
                        file_types=["image"]
                    )
                    batch_text_prompt = gr.Textbox(
                        label="Text Prompt",
                        placeholder='e.g., "person", "car"',
                        value="object"
                    )
                    batch_confidence = gr.Slider(
                        label="Confidence Threshold",
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.05
                    )
                    batch_button = gr.Button("Process Batch", variant="primary")
                
                with gr.Column():
                    batch_output_gallery = gr.Gallery(
                        label="Segmentation Results",
                        show_label=True,
                        elem_id="gallery"
                    )
                    batch_output_text = gr.Textbox(label="Results", lines=10)
            
            batch_button.click(
                segment_batch,
                inputs=[batch_images_input, batch_text_prompt, batch_confidence],
                outputs=[batch_output_gallery, batch_output_text]
            )
        
        # Tab 5: Model Info
        with gr.Tab("ℹ️ Model Info"):
            gr.Markdown("### System and Model Information")
            info_button = gr.Button("Refresh Info", variant="secondary")
            info_output = gr.Textbox(label="Information", lines=15)
            
            info_button.click(
                get_model_info,
                inputs=[],
                outputs=[info_output]
            )
            
            # Auto-load info on tab open
            demo.load(
                get_model_info,
                inputs=[],
                outputs=[info_output]
            )
    
    gr.Markdown("""
    ---
    ### Tips:
    - **Text Prompts**: Be specific! "person in red shirt" works better than "person"
    - **Box Coordinates**: Format is (x, y, width, height) in pixels
    - **Confidence Threshold**: Lower values = more detections, Higher values = fewer but more confident
    - **Video**: Supports MP4, AVI, MOV formats
    - **Batch Processing**: Process multiple images with the same prompt
    """)

if __name__ == "__main__":
    # Launch the interface
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,
        share=False,  # Set to True for public link
        show_error=True
    )

