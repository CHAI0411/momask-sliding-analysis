import numpy as np
import argparse
import re
from collections import defaultdict

def parse_bvh(filepath):
    """Simple BVH parser, returns joint hierarchy, frame data and frame time"""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Parse hierarchy
    stack = []
    joint_hierarchy = {}
    current_joint = None
    lines_iter = iter(lines)
    
    # Channel order mapping
    channel_order = []
    joint_channels = {}
    
    # Frame data storage
    frame_data = []
    frame_time = 0.0333  # default 30fps
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('HIERARCHY'):
            pass
        elif line.startswith('ROOT') or line.startswith('JOINT'):
            parts = line.split()
            joint_name = parts[1]
            joint_hierarchy[joint_name] = {'parent': current_joint, 'children': [], 'offset': None, 'channels': []}
            if current_joint is not None:
                joint_hierarchy[current_joint]['children'].append(joint_name)
            current_joint = joint_name
            stack.append(current_joint)
        elif line.startswith('End Site'):
            # Leaf node, skip next line
            end_site_name = f"{current_joint}_end"
            joint_hierarchy[end_site_name] = {'parent': current_joint, 'children': [], 'offset': None, 'channels': []}
            joint_hierarchy[current_joint]['children'].append(end_site_name)
            i += 2
        elif line.startswith('OFFSET'):
            offset = list(map(float, line.split()[1:]))
            if current_joint:
                joint_hierarchy[current_joint]['offset'] = offset
        elif line.startswith('CHANNELS'):
            parts = line.split()
            num = int(parts[1])
            channels = parts[2:2+num]
            joint_hierarchy[current_joint]['channels'] = channels
        elif line.startswith('MOTION'):
            break
        elif line.startswith('Frames:'):
            num_frames = int(line.split()[1])
        elif line.startswith('Frame Time:'):
            frame_time = float(line.split()[2])
        i += 1
    
    # Read frame data
    data_lines = []
    for line in lines[i:]:
        if line.strip():
            data_lines.append(line.strip())
    
    # Find start of numerical data
    frame_start_idx = i
    for idx in range(frame_start_idx, len(lines)):
        if re.match(r'^\s*[\d\.\-eE]+\s+', lines[idx]):
            frame_start_idx = idx
            break
    
    all_values = []
    for line in lines[frame_start_idx:]:
        if line.strip():
            vals = list(map(float, line.strip().split()))
            all_values.append(vals)
    
    num_frames = len(all_values)
    frame_data = np.array(all_values)
    
    return joint_hierarchy, frame_data, frame_time

def compute_joint_positions(joint_hierarchy, frame_data, frame_time):
    """Compute world coordinates for each joint per frame (simplified, ignoring rotation, for foot sliding)"""
    # Collect joints in order
    all_joints = []
    def collect(joint):
        all_joints.append(joint)
        for child in joint_hierarchy[joint]['children']:
            collect(child)
    # Find root
    root = None
    for j, info in joint_hierarchy.items():
        if info['parent'] is None:
            root = j
            break
    collect(root)
    
    # Build channel index mapping
    ch_map = {}
    ch_idx = 0
    for joint in all_joints:
        if joint in joint_hierarchy:
            channels = joint_hierarchy[joint]['channels']
            ch_map[joint] = (ch_idx, channels)
            ch_idx += len(channels)
    
    num_frames = frame_data.shape[0]
    root_positions = np.zeros((num_frames, 3))
    # Extract root translation channels
    if root in ch_map:
        start, chs = ch_map[root]
        for i, ch in enumerate(chs):
            if 'Xposition' in ch:
                root_positions[:, 0] = frame_data[:, start + i]
            elif 'Yposition' in ch:
                root_positions[:, 1] = frame_data[:, start + i]
            elif 'Zposition' in ch:
                root_positions[:, 2] = frame_data[:, start + i]
    
    # Identify foot joints by name
    foot_joints = [j for j in all_joints if 'Foot' in j or 'foot' in j or 'Ankle' in j or 'Toe' in j]
    common_foot = ['LeftFoot', 'RightFoot', 'lFoot', 'rFoot', 'LFoot', 'RFoot']
    for name in common_foot:
        if name in all_joints:
            foot_joints.append(name)
    foot_joints = list(set(foot_joints))
    
    # Compute foot positions (simplified: root position + static offset)
    foot_positions = {}
    for fj in foot_joints:
        offset = np.array(joint_hierarchy[fj]['offset']) if joint_hierarchy[fj]['offset'] is not None else np.zeros(3)
        foot_positions[fj] = root_positions + offset
    
    return foot_positions, num_frames, frame_time

def compute_slide_distance(foot_positions, threshold=0.05, fps=30):
    """
    Calculate sliding distance: when foot is likely in contact (low speed), sum the displacement per frame.
    Heuristic: if foot speed < threshold (m/frame), consider it in contact and its displacement should be near 0.
    Sliding distance = sum of displacement lengths over all contact frames.
    """
    total_slide = 0.0
    max_slide = 0.0
    total_frames_contact = 0
    for joint, pos in foot_positions.items():
        if len(pos) < 2:
            continue
        velocities = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        contact_mask = velocities < threshold
        slide_distances = velocities[contact_mask]
        total_slide += np.sum(slide_distances)
        max_slide = max(max_slide, np.max(slide_distances) if len(slide_distances) > 0 else 0)
        total_frames_contact += np.sum(contact_mask)
    avg_slide = total_slide / total_frames_contact if total_frames_contact > 0 else 0
    return avg_slide, max_slide, total_slide

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True, help='Path to original BVH file')
    parser.add_argument('--corrected', required=True, help='Path to corrected BVH file')
    args = parser.parse_args()
    
    # Parse original BVH
    print("Parsing original BVH...")
    hier_orig, frames_orig, dt_orig = parse_bvh(args.original)
    foot_pos_orig, num_f_orig, _ = compute_joint_positions(hier_orig, frames_orig, dt_orig)
    
    # Parse corrected BVH
    print("Parsing corrected BVH...")
    hier_corr, frames_corr, dt_corr = parse_bvh(args.corrected)
    foot_pos_corr, num_f_corr, _ = compute_joint_positions(hier_corr, frames_corr, dt_corr)
    
    # Compute slide distance (assuming 30 fps)
    fps_est = 30
    avg_orig, max_orig, _ = compute_slide_distance(foot_pos_orig, fps=fps_est)
    avg_corr, max_corr, _ = compute_slide_distance(foot_pos_corr, fps=fps_est)
    
    print("\n==== Slide Distance Comparison ====")
    print(f"Original animation: avg slide = {avg_orig:.4f} units/frame, max slide = {max_orig:.4f}")
    print(f"Corrected animation: avg slide = {avg_corr:.4f} units/frame, max slide = {max_corr:.4f}")
    print(f"Improvement (avg): {((avg_orig - avg_corr)/avg_orig*100):.1f}%" if avg_orig > 0 else "N/A")
    print(f"Improvement (max): {((max_orig - max_corr)/max_orig*100):.1f}%" if max_orig > 0 else "N/A")
    
if __name__ == '__main__':
    main()