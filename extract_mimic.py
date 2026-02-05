import os
import os.path as osp
import subprocess

data_root = '/home/szj/EHM-X/outputs/mimicmotion-white/self_select/'

video_fns = [fn for fn in os.listdir(data_root) if fn.endswith('.mp4')]

for vid_fn in video_fns:

    if 'self' in data_root:
        drive_name, start_frm, end_frm, video_name, _ = vid_fn.split('_')
        shot_id = '_'.join([start_frm, end_frm])
        render_dir = osp.join(data_root, video_name, shot_id, 'render')
    else:
        splits = vid_fn.split('_')
        drive_name, start_frm, end_frm, video_name = splits[:4]
        video_name = video_name.split('.')[0]
        shot_id = '_'.join([start_frm, end_frm])
        render_dir = osp.join(data_root, drive_name, video_name, 'render')
    
    # Create render directory if it doesn't exist
    os.makedirs(render_dir, exist_ok=True)
    
    # Extract frames from mp4 to render_dir
    video_path = osp.join(data_root, vid_fn)
    output_pattern = osp.join(render_dir, '%05d.png')
    
    cmd = [
        'ffmpeg',
        '-i', video_path,
        '-start_number', '0',
        output_pattern
    ]
    
    print(f"Extracting {vid_fn} to {render_dir}")
    subprocess.run(cmd, check=True)
    print(f"Done: {vid_fn}")


