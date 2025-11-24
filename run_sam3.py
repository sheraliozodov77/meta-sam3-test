"""
SAM3 Main Runner Script
Command-line interface for running SAM3 segmentation tasks
"""

import argparse
import sys
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="SAM3 Segmentation Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Text-based segmentation
  python run_sam3.py text image.jpg "person"
  
  # Box-based segmentation
  python run_sam3.py box image.jpg 100 100 200 200
  
  # Point-based segmentation
  python run_sam3.py point image.jpg 500 375
  
  # Video segmentation
  python run_sam3.py video video.mp4 "person"
  
  # Batch processing
  python run_sam3.py batch img1.jpg img2.jpg "car"
        """
    )
    
    subparsers = parser.add_subparsers(dest='mode', help='Segmentation mode')
    
    # Text segmentation
    text_parser = subparsers.add_parser('text', help='Text-based segmentation')
    text_parser.add_argument('image', help='Path to image file')
    text_parser.add_argument('prompt', help='Text prompt (e.g., "person", "car")')
    text_parser.add_argument('--output', '-o', default='outputs', help='Output directory')
    
    # Box segmentation
    box_parser = subparsers.add_parser('box', help='Box-based segmentation')
    box_parser.add_argument('image', help='Path to image file')
    box_parser.add_argument('x', type=float, help='Box x coordinate')
    box_parser.add_argument('y', type=float, help='Box y coordinate')
    box_parser.add_argument('w', type=float, help='Box width')
    box_parser.add_argument('h', type=float, help='Box height')
    box_parser.add_argument('--output', '-o', default='outputs', help='Output directory')
    
    # Point segmentation
    point_parser = subparsers.add_parser('point', help='Point-based segmentation')
    point_parser.add_argument('image', help='Path to image file')
    point_parser.add_argument('points', nargs='+', type=float, help='Point coordinates (x1 y1 [x2 y2 ...])')
    point_parser.add_argument('--output', '-o', default='outputs', help='Output directory')
    
    # Video segmentation
    video_parser = subparsers.add_parser('video', help='Video segmentation')
    video_parser.add_argument('video', help='Path to video file or folder of frames')
    video_parser.add_argument('prompt', help='Text prompt')
    video_parser.add_argument('--frame', type=int, default=0, help='Frame index for prompt')
    video_parser.add_argument('--output', '-o', default='outputs', help='Output directory')
    
    # Batch processing
    batch_parser = subparsers.add_parser('batch', help='Batch processing')
    batch_parser.add_argument('images', nargs='+', help='Image file paths')
    batch_parser.add_argument('prompt', help='Text prompt')
    batch_parser.add_argument('--output', '-o', default='outputs/batch', help='Output directory')
    
    args = parser.parse_args()
    
    if not args.mode:
        parser.print_help()
        return
    
    # Import and run appropriate script
    if args.mode == 'text':
        import sys
        sys.path.insert(0, 'scripts')
        from segment_text import segment_with_text
        segment_with_text(args.image, args.prompt, args.output)
    
    elif args.mode == 'box':
        import sys
        sys.path.insert(0, 'scripts')
        from segment_box_point import segment_with_box
        segment_with_box(args.image, [args.x, args.y, args.w, args.h], args.output)
    
    elif args.mode == 'point':
        import sys
        sys.path.insert(0, 'scripts')
        from segment_box_point import segment_with_points
        if len(args.points) % 2 != 0:
            print("[ERROR] Points must be in pairs (x1 y1 [x2 y2 ...])")
            return
        points = [[args.points[i], args.points[i+1]] for i in range(0, len(args.points), 2)]
        labels = [1] * len(points)  # All positive by default
        segment_with_points(args.image, points, labels, args.output)
    
    elif args.mode == 'video':
        import sys
        sys.path.insert(0, 'scripts')
        from segment_video import segment_video
        segment_video(args.video, args.prompt, args.output, args.frame)
    
    elif args.mode == 'batch':
        import sys
        sys.path.insert(0, 'scripts')
        from segment_batch_export import process_batch
        process_batch(args.images, args.prompt, args.output)

if __name__ == "__main__":
    main()

