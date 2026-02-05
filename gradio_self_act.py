import gradio as gr
import os
from pathlib import Path
from PIL import Image
import glob
import json

# Configuration
GUAVA_ROOT = "/home/szj/Playground/downloads/GUAVA/outputs"

# GT directory
GT_DIR = f"{GUAVA_ROOT}/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_white/render_self_act"

# Method configurations: {method_name: render_dir}
METHODS = {
    "v4.4a_cnn_1024": f"{GUAVA_ROOT}/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_white/render_self_act",
    "lhm": "/home/szj/EHM-X/outputs/lhm-white",
    "guava": f"{GUAVA_ROOT}/guava/lhmtrack_black/render_self_act",
    "mimic": "/home/szj/EHM-X/outputs/mimicmotion-white/self_select",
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

# Ref
REFERENCE_DIR = "/home/szj/err_empty_syn/ytb/EHM-X/ref_images/extract/"

# Output directory
OUTPUT_DIR = "/home/szj/EHM-X/outputs/compare-white-crop"

# Number of crop sets
NUM_CROP_SETS = 2


def get_shots_for_video(video_name):
    """Get all available shots for a given video."""
    if not video_name:
        return []
    
    video_path = os.path.join(GT_DIR, video_name)
    if not os.path.exists(video_path):
        return []
    
    shots = []
    for item in sorted(os.listdir(video_path)):
        shot_path = os.path.join(video_path, item)
        if os.path.isdir(shot_path):
            render_path = os.path.join(shot_path, "render")
            if os.path.exists(render_path):
                shots.append(item)
    
    return shots


def get_frame_count(video_name, shot_id):
    """Get the number of frames available for a video/shot."""
    if not video_name or not shot_id:
        return 0
    
    gt_path = os.path.join(GT_DIR, video_name, shot_id, "gt")
    if not os.path.exists(gt_path):
        return 0
    
    # Count PNG files
    png_files = glob.glob(os.path.join(gt_path, "*.png"))
    return len(png_files)


def load_image(render_dir, video_name, shot_id, frame_idx, is_gt=False):
    """Load an image from the specified path."""
    if not video_name or not shot_id:
        return None
    
    subdir = "gt" if is_gt else "render"
    image_path = os.path.join(render_dir, video_name, shot_id, subdir, f"{frame_idx:05d}.png")
    
    if os.path.exists(image_path):
        try:
            return Image.open(image_path)
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return None
    return None


def load_reference_image(video_name):
    """Load reference image for a video."""
    if not video_name:
        return None
    
    ref_path = os.path.join(REFERENCE_DIR, f"{video_name}_ref.png")
    if os.path.exists(ref_path):
        try:
            return Image.open(ref_path)
        except Exception as e:
            print(f"Error loading {ref_path}: {e}")
            return None
    return None


def update_shots(video_name):
    """Update shot dropdown when video changes."""
    shots = get_shots_for_video(video_name)
    if shots:
        return gr.Dropdown(choices=shots, value=shots[0], interactive=True)
    return gr.Dropdown(choices=[], value=None, interactive=False)


def update_frame_slider(video_name, shot_id):
    """Update frame slider when video or shot changes."""
    frame_count = get_frame_count(video_name, shot_id)
    if frame_count > 0:
        return gr.Slider(minimum=0, maximum=frame_count - 1, value=0, step=1, 
                        label=f"Frame (0-{frame_count-1})", interactive=True)
    return gr.Slider(minimum=0, maximum=0, value=0, step=1, label="Frame", interactive=False)


def display_images(video_name, shot_id, frame_idx):
    """Display reference, GT and all method images for comparison."""
    if not video_name or not shot_id:
        return [None] * (2 + len(METHODS))
    
    # Load reference image
    ref_image = load_reference_image(video_name)
    
    # Load GT image from gt subdirectory
    gt_image = load_image(GT_DIR, video_name, shot_id, frame_idx, is_gt=True)
    
    # Load method images from render subdirectory
    method_images = []
    for method_name in METHODS.keys():
        method_image = load_image(METHODS[method_name], video_name, shot_id, frame_idx, is_gt=False)
        method_images.append(method_image)
    
    return [ref_image, gt_image] + method_images


def apply_saved_crop(crop_coords_list, video_name, shot_id, frame_idx, crop_resolution=512):
    """Apply saved crop coordinates to new frame images. Handles list of crop sets."""
    if not crop_coords_list or not video_name or not shot_id:
        return [None] * NUM_CROP_SETS * (2 + len(METHODS))
    
    # Ensure crop_coords_list is a list
    if not isinstance(crop_coords_list, list):
        crop_coords_list = [crop_coords_list]
    
    # Load all images once
    ref_image = load_reference_image(video_name)
    gt_image = load_image(GT_DIR, video_name, shot_id, frame_idx, is_gt=True)
    method_images = []
    for method_name in METHODS.keys():
        method_image = load_image(METHODS[method_name], video_name, shot_id, frame_idx, is_gt=False)
        method_images.append(method_image)
    
    all_loaded = [ref_image, gt_image] + method_images
    
    if not gt_image:
        return [None] * NUM_CROP_SETS * (2 + len(METHODS))
    
    gt_width, gt_height = gt_image.size
    
    # Process each crop set
    all_result_crops = []
    
    for set_idx in range(NUM_CROP_SETS):
        # Get crop coords for this set (or None if not available)
        crop_coords = crop_coords_list[set_idx] if set_idx < len(crop_coords_list) else None
        
        if not crop_coords:
            # No crop for this set
            all_result_crops.extend([None] * (2 + len(METHODS)))
            continue
        
        ref_crop_box = crop_coords.get("ref") if isinstance(crop_coords, dict) else None
        gt_crop_box = crop_coords.get("gt") if isinstance(crop_coords, dict) else None
        
        if not gt_crop_box:
            all_result_crops.extend([None] * (2 + len(METHODS)))
            continue
        
        gt_left, gt_top, gt_right, gt_bottom = gt_crop_box
        
        # Handle ref image with its own crop box if available
        if ref_image and ref_crop_box:
            ref_left, ref_top, ref_right, ref_bottom = ref_crop_box
            ref_width, ref_height = ref_image.size
            
            # Use ref's own coordinates
            ref_cropped = ref_image.crop((ref_left, ref_top, ref_right, ref_bottom))
            ref_cropped_resized = ref_cropped.resize((crop_resolution, crop_resolution), Image.LANCZOS)
            all_result_crops.append(ref_cropped_resized)
        else:
            all_result_crops.append(None)
        
        # Handle GT and method images with GT crop box
        for img in all_loaded[1:]:  # Skip ref image
            if img:
                img_width, img_height = img.size
                
                # Convert GT crop box to this image's coordinate space
                img_left = int(gt_left * img_width / gt_width)
                img_top = int(gt_top * img_height / gt_height)
                img_right = int(gt_right * img_width / gt_width)
                img_bottom = int(gt_bottom * img_height / gt_height)
                
                # Crop the image
                cropped = img.crop((img_left, img_top, img_right, img_bottom))
                
                # Resize for display
                cropped_resized = cropped.resize((crop_resolution, crop_resolution), Image.LANCZOS)
                all_result_crops.append(cropped_resized)
            else:
                all_result_crops.append(None)
    
    return all_result_crops


def clear_crops():
    """Clear all crop displays and reset state."""
    # Return None for all crop images (NUM_CROP_SETS rows) + None for crop_state
    return [None] * NUM_CROP_SETS * (2 + len(METHODS)) + [None]


def load_saved_json(video_name, shot_id, frame_idx):
    """Load crop coordinates from saved JSON if it exists. Backward compatible with old format."""
    if not video_name or not shot_id:
        return None
    
    json_path = os.path.join(OUTPUT_DIR, video_name, shot_id, f"{frame_idx:05d}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                metadata = json.load(f)
                crop_coords = metadata.get("crop_coords")
                if crop_coords:
                    # Backward compatibility: convert old dict format to list format
                    if isinstance(crop_coords, dict):
                        # Old format: single dict
                        return [crop_coords]
                    elif isinstance(crop_coords, list):
                        # New format: list of dicts
                        return crop_coords
        except Exception as e:
            print(f"Error loading {json_path}: {e}")
    
    return None


def update_crop_state(loaded_json, current_state):
    """Update crop state with loaded JSON if available, otherwise keep current state."""
    if loaded_json:
        # Ensure we have NUM_CROP_SETS elements
        while len(loaded_json) < NUM_CROP_SETS:
            loaded_json.append(None)
        return loaded_json
    return current_state


def save_frame_and_crops(video_name, shot_id, frame_idx, crop_coords_list, crop_size, crop_resolution=512):
    """Save full images, cropped images, and metadata to disk. Handles list of crop sets."""
    if not video_name or not shot_id:
        return "❌ Error: No video or shot selected"
    
    # Ensure crop_coords_list is a list
    if crop_coords_list and not isinstance(crop_coords_list, list):
        crop_coords_list = [crop_coords_list]
    
    # Create output directory
    output_dir = os.path.join(OUTPUT_DIR, video_name, shot_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all images
    ref_image = load_reference_image(video_name)
    gt_image = load_image(GT_DIR, video_name, shot_id, frame_idx, is_gt=True)
    method_images = []
    for method_name in METHODS.keys():
        method_image = load_image(METHODS[method_name], video_name, shot_id, frame_idx, is_gt=False)
        method_images.append(method_image)
    
    all_images = [("ref", ref_image), ("gt", gt_image)] + [(name, img) for name, img in zip(METHODS.keys(), method_images)]
    
    # Save full images
    saved_files = []
    full_images_for_concat = []
    for method_name, img in all_images:
        if img:
            full_path = os.path.join(output_dir, f"{frame_idx:05d}_{method_name}.png")
            img.save(full_path)
            saved_files.append(full_path)
            full_images_for_concat.append(img)
    
    # Create and save horizontally concatenated full image
    if full_images_for_concat:
        # Resize all to GT resolution for consistent concatenation
        if gt_image:
            gt_width, gt_height = gt_image.size
            resized_full = []
            for img in full_images_for_concat:
                if img.size != (gt_width, gt_height):
                    resized_full.append(img.resize((gt_width, gt_height), Image.LANCZOS))
                else:
                    resized_full.append(img)
            
            # Concatenate horizontally
            total_width = sum(img.width for img in resized_full)
            max_height = max(img.height for img in resized_full)
            combined_full = Image.new('RGB', (total_width, max_height))
            
            x_offset = 0
            for img in resized_full:
                combined_full.paste(img, (x_offset, 0))
                x_offset += img.width
            
            combined_full_path = os.path.join(output_dir, f"{frame_idx:05d}_combined.png")
            combined_full.save(combined_full_path)
            saved_files.append(combined_full_path)
    
    # Save cropped images if crop coordinates exist (handle multiple sets)
    if crop_coords_list and gt_image:
        gt_width, gt_height = gt_image.size
        
        for set_idx, crop_coords in enumerate(crop_coords_list):
            if not crop_coords:
                continue
                
            crop_images_for_concat = []
            ref_crop_box = crop_coords.get("ref") if isinstance(crop_coords, dict) else None
            gt_crop_box = crop_coords.get("gt") if isinstance(crop_coords, dict) else None
            
            if not gt_crop_box:
                continue
            
            gt_left, gt_top, gt_right, gt_bottom = gt_crop_box
            
            # Crop ref image with its own crop box
            if ref_image and ref_crop_box:
                ref_left, ref_top, ref_right, ref_bottom = ref_crop_box
                ref_cropped = ref_image.crop((ref_left, ref_top, ref_right, ref_bottom))
                
                ref_crop_path = os.path.join(output_dir, f"{frame_idx:05d}_ref_crop_set{set_idx}.png")
                ref_cropped.save(ref_crop_path)
                saved_files.append(ref_crop_path)
                crop_images_for_concat.append(ref_cropped)
            
            # Crop GT and method images with GT crop box
            for method_name, img in all_images[1:]:  # Skip ref
                if img:
                    img_width, img_height = img.size
                    
                    # Convert GT crop box to this image's coordinate space
                    img_left = int(gt_left * img_width / gt_width)
                    img_top = int(gt_top * img_height / gt_height)
                    img_right = int(gt_right * img_width / gt_width)
                    img_bottom = int(gt_bottom * img_height / gt_height)
                    
                    # Crop the image
                    cropped = img.crop((img_left, img_top, img_right, img_bottom))
                    
                    # Save crop
                    crop_path = os.path.join(output_dir, f"{frame_idx:05d}_{method_name}_crop_set{set_idx}.png")
                    cropped.save(crop_path)
                    saved_files.append(crop_path)
                    crop_images_for_concat.append(cropped)
            
            # Create and save horizontally concatenated crop image for this set
            if crop_images_for_concat:
                # Method 1: Resize with gaps (spacing = GT width)
                resized_crops_gap = []
                for img in crop_images_for_concat:
                    resized_crops_gap.append(img.resize((crop_resolution, crop_resolution), Image.LANCZOS))
                
                # Calculate dimensions: width = GT width * N, height = crop_resolution
                gt_width_single = gt_image.size[0]
                num_crops = len(resized_crops_gap)
                combined_width = gt_width_single * num_crops
                combined_height = crop_resolution
                
                # Create RGBA image with transparent background
                combined_crop_with_gap = Image.new('RGBA', (combined_width, combined_height), (0, 0, 0, 0))
                
                # Paste each crop at intervals of GT width
                for i, img in enumerate(resized_crops_gap):
                    # Convert crop to RGBA if needed
                    if img.mode != 'RGBA':
                        img = img.convert('RGBA')
                    x_position = i * gt_width_single
                    combined_crop_with_gap.paste(img, (x_position, 0))
                
                combined_crop_gap_path = os.path.join(output_dir, f"{frame_idx:05d}_combined_crop_set{set_idx}_with_gap.png")
                combined_crop_with_gap.save(combined_crop_gap_path)
                saved_files.append(combined_crop_gap_path)
                
                # Method 2: Resize to GT resolution and concat without gaps
                resized_crops_gt = []
                for img in crop_images_for_concat:
                    resized_crops_gt.append(img.resize((gt_width_single, gt_height), Image.LANCZOS))
                
                # Calculate dimensions for no-gap version
                total_width_no_gap = sum(img.width for img in resized_crops_gt)
                max_height_no_gap = max(img.height for img in resized_crops_gt)
                
                # Create RGB image
                combined_crop_no_gap = Image.new('RGB', (total_width_no_gap, max_height_no_gap))
                
                # Paste each crop directly next to each other
                x_offset = 0
                for img in resized_crops_gt:
                    combined_crop_no_gap.paste(img, (x_offset, 0))
                    x_offset += img.width
                
                combined_crop_no_gap_path = os.path.join(output_dir, f"{frame_idx:05d}_combined_crop_set{set_idx}_no_gap.png")
                combined_crop_no_gap.save(combined_crop_no_gap_path)
                saved_files.append(combined_crop_no_gap_path)
    
    # Save metadata JSON
    metadata = {
        "video_name": video_name,
        "shot_id": shot_id,
        "frame_idx": frame_idx,
        "crop_size": crop_size,
        "crop_coords": crop_coords_list,  # Save as list
        "methods": list(METHODS.keys()),
        "gt_dir": GT_DIR,
        "method_dirs": METHODS,
    }
    
    json_path = os.path.join(output_dir, f"{frame_idx:05d}.json")
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    saved_files.append(json_path)
    
    return f"✓ Saved {len(saved_files)} files to {output_dir}"


def crop_at_click(evt: gr.SelectData, crop_size, video_name, shot_id, frame_idx, clicked_image_idx, active_set_idx, current_crop_state, crop_resolution=512):
    """Crop a square region centered at click coordinates from all images.
    Handles different image resolutions by converting coordinates to GT space.
    Reference image has its own independent crop box.
    Only updates the active set selected by radio button.
    """
    if not video_name or not shot_id:
        return [None] * NUM_CROP_SETS * (2 + len(METHODS)) + [None]
    
    # Get click coordinates from the clicked image
    click_x, click_y = evt.index[0], evt.index[1]
    
    # Load all images
    ref_image = load_reference_image(video_name)
    gt_image = load_image(GT_DIR, video_name, shot_id, frame_idx, is_gt=True)
    method_images = []
    for method_name in METHODS.keys():
        method_image = load_image(METHODS[method_name], video_name, shot_id, frame_idx, is_gt=False)
        method_images.append(method_image)
    
    all_loaded = [ref_image, gt_image] + method_images
    
    if not all_loaded[clicked_image_idx]:
        return [None] * (2 + len(METHODS)) + [None]
    
    # Get clicked image dimensions
    clicked_img = all_loaded[clicked_image_idx]
    clicked_width, clicked_height = clicked_img.size
    
    # Preserve existing crop state or create new list
    if current_crop_state and isinstance(current_crop_state, list):
        crop_state_list = [item.copy() if item else {"ref": None, "gt": None} for item in current_crop_state]
    else:
        crop_state_list = [{"ref": None, "gt": None} for _ in range(NUM_CROP_SETS)]
    
    # Ensure we have the active set initialized
    if active_set_idx >= len(crop_state_list):
        while len(crop_state_list) <= active_set_idx:
            crop_state_list.append({"ref": None, "gt": None})
    
    if not crop_state_list[active_set_idx]:
        crop_state_list[active_set_idx] = {"ref": None, "gt": None}
    
    # Calculate crop boxes based on which image was clicked
    if clicked_image_idx == 0:  # Clicked on reference image
        if not ref_image:
            return [None] * (2 + len(METHODS)) + [None]
        
        ref_width, ref_height = ref_image.size
        
        # Calculate crop box in ref image space
        half_size = crop_size // 2
        ref_left = max(0, click_x - half_size)
        ref_top = max(0, click_y - half_size)
        ref_right = min(ref_width, ref_left + crop_size)
        ref_bottom = min(ref_height, ref_top + crop_size)
        
        # Adjust to maintain square
        if ref_right - ref_left < crop_size:
            ref_left = max(0, ref_right - crop_size)
        if ref_bottom - ref_top < crop_size:
            ref_top = max(0, ref_bottom - crop_size)
        
        # Update only ref crop box for active set, preserve GT
        crop_state_list[active_set_idx]["ref"] = (ref_left, ref_top, ref_right, ref_bottom)
        
    else:  # Clicked on GT or method image
        if not gt_image:
            return [None] * NUM_CROP_SETS * (2 + len(METHODS)) + [None]
        
        gt_width, gt_height = gt_image.size
        
        # Convert click coordinates from clicked image space to GT image space
        gt_x = int(click_x * gt_width / clicked_width)
        gt_y = int(click_y * gt_height / clicked_height)
        
        # Calculate crop box in GT image space
        half_size = crop_size // 2
        gt_left = max(0, gt_x - half_size)
        gt_top = max(0, gt_y - half_size)
        gt_right = min(gt_width, gt_left + crop_size)
        gt_bottom = min(gt_height, gt_top + crop_size)
        
        # Adjust to maintain square
        if gt_right - gt_left < crop_size:
            gt_left = max(0, gt_right - crop_size)
        if gt_bottom - gt_top < crop_size:
            gt_top = max(0, gt_bottom - crop_size)
        
        # Update only GT crop box for active set, preserve ref
        crop_state_list[active_set_idx]["gt"] = (gt_left, gt_top, gt_right, gt_bottom)
    
    # Now generate crops for display - show all available crops for all sets
    all_result_crops = []
    
    for set_idx in range(NUM_CROP_SETS):
        crop_state_dict = crop_state_list[set_idx] if set_idx < len(crop_state_list) else None
        
        if not crop_state_dict:
            all_result_crops.extend([None] * (2 + len(METHODS)))
            continue
        
        # Ref crop
        if ref_image and crop_state_dict.get("ref"):
            ref_left, ref_top, ref_right, ref_bottom = crop_state_dict["ref"]
            ref_cropped = ref_image.crop((ref_left, ref_top, ref_right, ref_bottom))
            ref_cropped_resized = ref_cropped.resize((crop_resolution, crop_resolution), Image.LANCZOS)
            all_result_crops.append(ref_cropped_resized)
        else:
            all_result_crops.append(None)
        
        # GT and method crops
        if gt_image and crop_state_dict.get("gt"):
            gt_left, gt_top, gt_right, gt_bottom = crop_state_dict["gt"]
            gt_width, gt_height = gt_image.size
            
            for img in all_loaded[1:]:  # GT and methods
                if img:
                    img_width, img_height = img.size
                    
                    # Convert GT crop box to this image's coordinate space
                    img_left = int(gt_left * img_width / gt_width)
                    img_top = int(gt_top * img_height / gt_height)
                    img_right = int(gt_right * img_width / gt_width)
                    img_bottom = int(gt_bottom * img_height / gt_height)
                    
                    # Crop the image
                    cropped = img.crop((img_left, img_top, img_right, img_bottom))
                    
                    # Resize for display
                    cropped_resized = cropped.resize((crop_resolution, crop_resolution), Image.LANCZOS)
                    all_result_crops.append(cropped_resized)
                else:
                    all_result_crops.append(None)
        else:
            # No GT crops for this set
            all_result_crops.extend([None] * (1 + len(METHODS)))
    
    # Return crops for all sets + crop state list
    return all_result_crops + [crop_state_list]


# Create Gradio interface
with gr.Blocks(title="EHM-X Rendering Comparison") as demo:
    gr.Markdown("# EHM-X Rendering Comparison")
    
    # Display method paths
    gr.Markdown("## Method Configurations")
    with gr.Row():
        with gr.Column():
            gr.Markdown(f"**GT**: `{GT_DIR}`")
            for method_name, path in METHODS.items():
                gr.Markdown(f"**{method_name}**: `{path}`")
    
    gr.Markdown("---")
    
    # Controls
    gr.Markdown("## Controls")
    with gr.Row():
        video_dropdown = gr.Dropdown(
            choices=VIDEO_LIST,
            value=VIDEO_LIST[0] if VIDEO_LIST else None,
            label="Select Video",
            interactive=True
        )
        
        initial_shots = get_shots_for_video(VIDEO_LIST[0]) if VIDEO_LIST else []
        shot_dropdown = gr.Dropdown(
            choices=initial_shots,
            value=initial_shots[0] if initial_shots else None,
            label="Select Shot",
            interactive=True
        )
        
        crop_size_slider = gr.Slider(
            minimum=32,
            maximum=512,
            value=200,
            step=8,
            label="Crop Size (pixels)",
            interactive=True
        )
        
        crop_resolution_slider = gr.Slider(
            minimum=128,
            maximum=1024,
            value=512,
            step=64,
            label="Crop Display/Save Resolution",
            interactive=True
        )
        
        active_set_radio = gr.Radio(
            choices=list(range(NUM_CROP_SETS)),
            value=0,
            label="Active Crop Set",
            interactive=True
        )
    
    with gr.Row():
        initial_frame_count = get_frame_count(VIDEO_LIST[0], initial_shots[0]) if VIDEO_LIST and initial_shots else 0
        frame_slider = gr.Slider(
            minimum=0,
            maximum=max(0, initial_frame_count - 1),
            value=0,
            step=1,
            label=f"Frame (0-{max(0, initial_frame_count - 1)})",
            interactive=True
        )
        
        with gr.Column():
            save_button = gr.Button("💾 Save Frame", variant="primary")
            save_status = gr.Textbox(label="Save Status", value="", interactive=False)
    
    # State to store crop coordinates for all sets
    crop_state = gr.State(value=None)  # Will store list: [{"ref": box, "gt": box}, {"ref": box, "gt": box}]
    loaded_json = gr.State(value=None)  # Temporary state for loaded JSON
    
    gr.Markdown("---")
    
    # Image display - Full images
    gr.Markdown("## Full Images (Click to Crop)")
    with gr.Row():
        ref_image = gr.Image(label="Reference", type="pil")
        gt_image = gr.Image(label="Ground Truth", type="pil")
        method_images = []
        method_names = list(METHODS.keys())
        for method_name in method_names:
            method_images.append(gr.Image(label=method_name, type="pil"))
    
    # Cropped images - multiple rows for multiple sets
    gr.Markdown("## Cropped Regions")
    all_crops = []
    for set_idx in range(NUM_CROP_SETS):
        gr.Markdown(f"### Set {set_idx}")
        with gr.Row():
            ref_crop = gr.Image(label=f"Reference (Set {set_idx})", type="pil")
            gt_crop = gr.Image(label=f"Ground Truth (Set {set_idx})", type="pil")
            method_crops_row = []
            for method_name in method_names:
                method_crops_row.append(gr.Image(label=f"{method_name} (Set {set_idx})", type="pil"))
            all_crops.extend([ref_crop, gt_crop] + method_crops_row)
    
    # All image components for easier reference
    all_images = [ref_image, gt_image] + method_images
    
    # Event handlers
    video_dropdown.change(
        fn=update_shots,
        inputs=[video_dropdown],
        outputs=[shot_dropdown]
    ).then(
        fn=update_frame_slider,
        inputs=[video_dropdown, shot_dropdown],
        outputs=[frame_slider]
    ).then(
        fn=display_images,
        inputs=[video_dropdown, shot_dropdown, frame_slider],
        outputs=all_images
    ).then(
        fn=clear_crops,
        inputs=[],
        outputs=all_crops + [crop_state]
    )
    
    shot_dropdown.change(
        fn=update_frame_slider,
        inputs=[video_dropdown, shot_dropdown],
        outputs=[frame_slider]
    ).then(
        fn=display_images,
        inputs=[video_dropdown, shot_dropdown, frame_slider],
        outputs=all_images
    ).then(
        fn=clear_crops,
        inputs=[],
        outputs=all_crops + [crop_state]
    )
    
    frame_slider.change(
        fn=display_images,
        inputs=[video_dropdown, shot_dropdown, frame_slider],
        outputs=all_images
    ).then(
        fn=load_saved_json,
        inputs=[video_dropdown, shot_dropdown, frame_slider],
        outputs=[loaded_json]
    ).then(
        fn=update_crop_state,
        inputs=[loaded_json, crop_state],
        outputs=[crop_state]
    ).then(
        fn=apply_saved_crop,
        inputs=[crop_state, video_dropdown, shot_dropdown, frame_slider, crop_resolution_slider],
        outputs=all_crops
    )
    
    # Click handlers for cropping
    # We need to create separate functions for each image index
    def make_crop_handler(image_idx):
        def handler(evt: gr.SelectData, crop_sz, vid, shot, frame, active_set, current_state, crop_res):
            return crop_at_click(evt, crop_sz, vid, shot, frame, image_idx, active_set, current_state, crop_res)
        return handler
    
    for idx, img in enumerate(all_images):
        img.select(
            fn=make_crop_handler(idx),
            inputs=[crop_size_slider, video_dropdown, shot_dropdown, frame_slider, active_set_radio, crop_state, crop_resolution_slider],
            outputs=all_crops + [crop_state]
        )
    
    # Save button handler
    save_button.click(
        fn=save_frame_and_crops,
        inputs=[video_dropdown, shot_dropdown, frame_slider, crop_state, crop_size_slider, crop_resolution_slider],
        outputs=[save_status]
    )
    
    # Initial load
    demo.load(
        fn=display_images,
        inputs=[video_dropdown, shot_dropdown, frame_slider],
        outputs=all_images
    )


if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=8961)

