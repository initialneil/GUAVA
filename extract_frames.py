#!/usr/bin/env python3
"""
Extract frames from video files.
"""

import os
import json
import argparse
from pathlib import Path
import cv2
from tqdm import tqdm
from utils.general_utils import parallel_foreach


def get_video_files(video_path):
    """
    Get list of MP4 video files.
    
    Args:
        video_path: Path to video file or folder containing videos
        
    Returns:
        List of video file paths
    """
    video_path = Path(video_path)
    
    if video_path.is_file():
        if video_path.suffix.lower() == '.mp4':
            return [video_path]
        else:
            raise ValueError(f"File {video_path} is not an MP4 file")
    elif video_path.is_dir():
        # Only get MP4 files in the root directory, no subdirectories
        video_files = list(video_path.glob('*.mp4'))
        if not video_files:
            raise ValueError(f"No MP4 files found in {video_path}")
        return sorted(video_files)
    else:
        raise ValueError(f"Path {video_path} does not exist")


def extract_from_video(func_args):
    """
    Extract frames from a single video file.
    
    Args:
        func_args: Dict containing:
            video_path: Path to the video file
            output_root: Root directory for output
            target_fps: Target FPS for extraction (None = extract all frames)
    """
    video_path = Path(func_args['video_path'])
    output_root = Path(func_args['output_root'])
    target_fps = func_args.get('target_fps', None)
    show_progress = func_args.get('show_progress', False)
    skip_last_seconds = func_args.get('skip_last_seconds', 0)
    
    # Get video name without extension
    video_name = video_path.stem
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Processing video: {video_name}")
    print(f"  Total frames: {total_frames}")
    print(f"  Video FPS: {video_fps}")
    
    # Calculate frame interval
    if target_fps is None:
        frame_interval = 1
        print(f"  Extracting all frames")
    else:
        frame_interval = max(1, int(video_fps / target_fps))
        print(f"  Target FPS: {target_fps}, Frame interval: {frame_interval}")
    
    # Create segment ID
    seg_id = f"000000_{total_frames:06d}"
    
    # Create output directory
    output_dir = output_root / video_name / seg_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract frames
    frame_idx = 0
    saved_frame_idx = 0
    frames_keys = []
    
    with tqdm(total=total_frames, desc=f"Extracting frames from {video_name}", disable=not show_progress) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Save frame if it matches the interval
            if frame_idx % frame_interval == 0:
                # Save frame as JPG
                frame_filename = f"{saved_frame_idx:06d}.jpg"
                frame_path = output_dir / frame_filename
                cv2.imwrite(str(frame_path), frame)
                
                # Add to frames_keys list (without extension)
                frames_keys.append(f"{seg_id}_{saved_frame_idx:06d}")
                saved_frame_idx += 1
            
            frame_idx += 1
            pbar.update(1)
    
    cap.release()
    
    # List actual saved JPG files to verify
    saved_files = sorted(list(output_dir.glob('*.jpg')))
    actual_frames_num = len(saved_files)
    
    print(f"  Extracted {actual_frames_num} frames to {output_dir}")
    
    # Calculate frames to skip based on skip_last_seconds
    if skip_last_seconds > 0:
        # Calculate effective FPS (either target_fps or video_fps)
        effective_fps = target_fps if target_fps is not None else video_fps
        # Calculate number of frames to skip from the end
        skip_frames = int(skip_last_seconds * effective_fps)
        # Adjust frames_keys and actual_frames_num
        if skip_frames > 0:
            frames_keys = frames_keys[:-skip_frames] if skip_frames < len(frames_keys) else []
            actual_frames_num = len(frames_keys)
            print(f"  Skipped last {skip_last_seconds} seconds ({skip_frames} frames)")
    
    # Create videos_info.json
    videos_info = {
        video_name: {
            "frames_num": actual_frames_num,
            "frames_keys": frames_keys
        }
    }
    
    info_path = output_root / video_name / "videos_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(videos_info, f, ensure_ascii=False, indent=4)
    
    print(f"  Saved videos_info.json to {info_path}")
    
    return actual_frames_num


def main():
    parser = argparse.ArgumentParser(description='Extract frames from video files')
    parser.add_argument('--video_path', type=str, required=True,
                        help='Path to video file or folder containing videos')
    parser.add_argument('--output_root', type=str, required=True,
                        help='Root directory for output frames')
    parser.add_argument('--fps', type=float, default=None,
                        help='Target FPS for extraction (default: None, extract all frames)')
    parser.add_argument('--skip_last_seconds', type=float, default=0,
                        help='Skip last N seconds when writing videos_info.json (default: 0)')
    
    args = parser.parse_args()
    
    # Get list of video files
    video_files = get_video_files(args.video_path)
    print(f"Found {len(video_files)} video file(s)")
    
    # Process each video
    show_progress = (len(video_files) == 1)
    args_list = []
    for video_file in video_files:
        func_args = {
            'video_path': video_file,
            'output_root': args.output_root,
            'target_fps': args.fps,
            'show_progress': show_progress,
            'skip_last_seconds': args.skip_last_seconds
        }
        args_list.append(func_args)

    num_frames_list = parallel_foreach(extract_from_video, args_list, show_tqdm=True, max_workers=8)
    print(f"Extracted frames from {len(num_frames_list)} videos")
    print(f"Total frames extracted: {sum(num_frames_list)}")
    

if __name__ == '__main__':
    main()
