import os
import glob
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm

# Configuration
GUAVA_ROOT = "/home/szj/Playground/downloads/GUAVA/outputs"

# GT directory
GT_DIR = f"{GUAVA_ROOT}/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act"

# Method configurations in display order: {method_name: render_dir}
METHODS = {
    "gt": GT_DIR,
    "v4.4a_cnn_1024": f"{GUAVA_ROOT}/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act",
    "guava": f"{GUAVA_ROOT}/guava/lhmtrack_black/render_self_act",
    "lhm": "/home/szj/EHM-X/outputs/lhm-black",
}

# Video list
VIDEO_LIST = [
    "-nKdufEaL8k",
    "08ZWROqoTZo",
    "0bRocfcPhHU",
    "2ZviHInGBJQ",
    "3-UcGCnJ14c",
    "LhszKevcH30",
    "XyTcINLKq4c",
    "b28brIs1OmM",
    "d-8n24ZwZcQ",
    "jQ95xlZeHo8",
    "nFEgRt2EH1g",
    "rmfzwwrCrrU",
]

# Output directory
OUTPUT_DIR = "/home/szj/EHM-X/outputs/compare-black"


def get_shots_for_video(video_name):
    """Get all available shots for a given video."""
    video_path = os.path.join(GT_DIR, video_name)
    if not os.path.exists(video_path):
        return []
    
    shots = []
    for item in sorted(os.listdir(video_path)):
        shot_path = os.path.join(video_path, item)
        if os.path.isdir(shot_path):
            gt_path = os.path.join(shot_path, "gt")
            if os.path.exists(gt_path):
                shots.append(item)
    
    return shots


def get_frame_count(video_name, shot_id):
    """Get the number of frames available for a video/shot."""
    gt_path = os.path.join(GT_DIR, video_name, shot_id, "gt")
    if not os.path.exists(gt_path):
        return 0
    
    # Count PNG files
    png_files = glob.glob(os.path.join(gt_path, "*.png"))
    return len(png_files)


def load_image(render_dir, video_name, shot_id, frame_idx, is_gt=False):
    """Load an image from the specified path."""
    subdir = "gt" if is_gt else "render"
    image_path = os.path.join(render_dir, video_name, shot_id, subdir, f"{frame_idx:05d}.png")
    
    if os.path.exists(image_path):
        try:
            return Image.open(image_path)
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return None
    return None


def get_gt_resolution(video_name, shot_id):
    """Get the resolution of GT images."""
    gt_image = load_image(GT_DIR, video_name, shot_id, 0, is_gt=True)
    if gt_image:
        return gt_image.size
    return None


def create_comparison_video(video_name, shot_id, output_path):
    """Create a comparison video for a single shot."""
    # Get GT resolution
    gt_width, gt_height = get_gt_resolution(video_name, shot_id)
    if not gt_width:
        print(f"  Warning: Could not get GT resolution for {video_name}/{shot_id}")
        return False
    
    # Get frame count
    frame_count = get_frame_count(video_name, shot_id)
    if frame_count == 0:
        print(f"  Warning: No frames found for {video_name}/{shot_id}")
        return False
    
    # Setup video writer
    # Concatenate horizontally: 4 videos side by side
    output_width = gt_width * 4
    output_height = gt_height
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 30.0
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
    
    print(f"  Creating comparison video: {output_path}")
    print(f"  Resolution: {output_width}x{output_height}, Frames: {frame_count}")
    
    # Process each frame
    for frame_idx in tqdm(range(frame_count), desc=f"  Processing frames"):
        # Load images from all methods
        frames = []
        
        # Order: gt, v4.4a, guava, lhm
        method_order = ["gt", "v4.4a_cnn_1024", "guava", "lhm"]
        
        for method_name in method_order:
            render_dir = METHODS[method_name]
            is_gt = (method_name == "gt")
            
            img = load_image(render_dir, video_name, shot_id, frame_idx, is_gt=is_gt)
            
            if img:
                # Resize to GT resolution
                if img.size != (gt_width, gt_height):
                    img = img.resize((gt_width, gt_height), Image.LANCZOS)
                
                # Convert PIL to numpy array (RGB)
                img_np = np.array(img)
                
                # Convert RGB to BGR for OpenCV
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                frames.append(img_bgr)
            else:
                # Create a black placeholder if image not found
                black_frame = np.zeros((gt_height, gt_width, 3), dtype=np.uint8)
                frames.append(black_frame)
        
        # Concatenate horizontally
        concatenated = np.hstack(frames)
        
        # Write frame
        video_writer.write(concatenated)
    
    video_writer.release()
    print(f"  ✓ Saved: {output_path}")
    return True


def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 80)
    print("EHM-X Results Comparison Video Generator")
    print("=" * 80)
    print(f"GT Directory: {GT_DIR}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Method Order: gt, v4.4a_cnn_1024, guava, lhm")
    print("=" * 80)
    
    # Process each video
    total_videos = 0
    successful_videos = 0
    
    for video_name in VIDEO_LIST:
        print(f"\nProcessing video: {video_name}")
        
        # Get all shots for this video
        shots = get_shots_for_video(video_name)
        if not shots:
            print(f"  Warning: No shots found for {video_name}")
            continue
        
        print(f"  Found {len(shots)} shot(s): {', '.join(shots)}")
        
        # Process each shot
        for shot_id in shots:
            total_videos += 1
            output_filename = f"{video_name}_{shot_id}_comp.mp4"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            # Skip if already exists
            if os.path.exists(output_path):
                print(f"  ⊙ Skipping (already exists): {output_filename}")
                successful_videos += 1
                continue
            
            # Create comparison video
            success = create_comparison_video(video_name, shot_id, output_path)
            if success:
                successful_videos += 1
    
    # Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"Total shots processed: {total_videos}")
    print(f"Successful: {successful_videos}")
    print(f"Failed: {total_videos - successful_videos}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
