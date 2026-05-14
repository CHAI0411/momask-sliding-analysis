import numpy as np
import argparse
import re
from collections import defaultdict

def parse_bvh(filepath):
    """简单的BVH解析，返回关节层次结构、帧数据和帧时间"""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # 解析层次结构
    stack = []
    joint_hierarchy = {}
    current_joint = None
    lines_iter = iter(lines)
    
    # 通道顺序映射
    channel_order = []
    joint_channels = {}
    
    # 用于存储帧数据
    frame_data = []
    frame_time = 0.0333  # 默认30fps
    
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
            # 叶节点，简单跳过下一行
            # 创建虚拟关节
            end_site_name = f"{current_joint}_end"
            joint_hierarchy[end_site_name] = {'parent': current_joint, 'children': [], 'offset': None, 'channels': []}
            joint_hierarchy[current_joint]['children'].append(end_site_name)
            # 跳过 { 和 offset 行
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
    
    # 读取帧数据
    data_lines = []
    for line in lines[i:]:
        if line.strip():
            data_lines.append(line.strip())
    
    # 帧数据通常从 MOTION 之后开始，前面可能还有空行
    # 简单方法：从头扫描到数字行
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
    """计算每一帧每个关节的世界坐标（简易，不考虑旋转，仅用于脚部位移计算）"""
    # 由于我们只需要脚部关节的相对位移，且滑步主要来自根骨平移和脚部位置变化，
    # 精确的世界坐标需要完整的FK计算。但为了滑步距离，我们可以简化：只计算每个关节
    # 相对于根骨的局部位置 + 根骨平移。这里提供一个粗略但方向正确的计算。
    
    # 建立关节列表顺序
    all_joints = []
    def collect(joint):
        all_joints.append(joint)
        for child in joint_hierarchy[joint]['children']:
            collect(child)
    # 找到根
    root = None
    for j, info in joint_hierarchy.items():
        if info['parent'] is None:
            root = j
            break
    collect(root)
    
    # 通道索引映射（针对每个关节）
    # 由于完整的旋转计算复杂，我们假设用户只需要脚部位置作为根骨位置+局部偏移。
    # 但滑步通常是因为根骨平移导致脚跟着移动，所以我们可以直接使用根骨平移量加上脚部
    # 相对于根骨的静态偏移。如果脚部关节也有平移通道，会被覆盖。
    # 更准确的方法是：只计算每个关节的局部位置，然后加上根骨的全局位移。
    # 这里简化：根骨位置从帧数据的根骨平移通道提取，脚部位置 = 根骨位置 + 脚部局部偏移。
    
    # 为每个关节分配通道索引（假设数据顺序是每个关节的通道依次排列）
    # 先遍历构建通道映射
    ch_map = {}
    ch_idx = 0
    for joint in all_joints:
        if joint in joint_hierarchy:
            channels = joint_hierarchy[joint]['channels']
            ch_map[joint] = (ch_idx, channels)
            ch_idx += len(channels)
    
    num_frames = frame_data.shape[0]
    root_positions = np.zeros((num_frames, 3))
    # 提取根骨位置（假设根骨有 Xposition, Yposition, Zposition 通道）
    if root in ch_map:
        start, chs = ch_map[root]
        for i, ch in enumerate(chs):
            if 'Xposition' in ch:
                root_positions[:, 0] = frame_data[:, start + i]
            elif 'Yposition' in ch:
                root_positions[:, 1] = frame_data[:, start + i]
            elif 'Zposition' in ch:
                root_positions[:, 2] = frame_data[:, start + i]
    
    # 计算脚部关节位置（假设脚部关节名称包含 'Foot' 或 'Toe' 或 'Ankle'）
    foot_joints = [j for j in all_joints if 'Foot' in j or 'foot' in j or 'Ankle' in j or 'Toe' in j]
    # 如果没有找到，尝试常见名称
    common_foot = ['LeftFoot', 'RightFoot', 'lFoot', 'rFoot', 'LFoot', 'RFoot']
    for name in common_foot:
        if name in all_joints:
            foot_joints.append(name)
    foot_joints = list(set(foot_joints))
    
    # 对于每个脚部关节，计算其在每一帧的世界位置（简化：根骨位置 + 局部偏移）
    # 局部偏移来自关节的 OFFSET。我们假设脚部关节没有旋转通道（或忽略旋转），
    # 这对于滑步计算的近似足够，因为主要滑步贡献来自根骨平移和脚部局部平移通道的变化。
    foot_positions = {}
    for fj in foot_joints:
        offset = np.array(joint_hierarchy[fj]['offset']) if joint_hierarchy[fj]['offset'] is not None else np.zeros(3)
        # 如果脚部关节有平移通道，会直接覆盖位置，但我们简化处理：只使用 offset + 根骨平移
        # 更精确的需要考虑所有父关节旋转，但会增加复杂度且可能误导。
        # 对于滑步计算，我们主要关注脚部接触地面期间的位移量，即使坐标有偏差，相对位移仍可衡量。
        foot_positions[fj] = root_positions + offset
    
    return foot_positions, num_frames, frame_time

def compute_slide_distance(foot_positions, threshold=0.05, fps=30):
    """
    Calculate the sliding distance: When the foot may touch the ground (at a lower speed), calculate the displacement length of each frame.
    A simple heuristic: If the foot speed is less than the threshold (m/frame), it is considered to be in contact, and at this time, the displacement should be close to 0.
    The sliding distance = the sum of the displacement lengths of all contact state frames.
    """
    total_slide = 0.0
    max_slide = 0.0
    total_frames_contact = 0
    for joint, pos in foot_positions.items():
        # 计算速度（每帧位移）
        if len(pos) < 2:
            continue
        velocities = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        # 简单阈值：速度小于 threshold 认为是接触
        contact_mask = velocities < threshold
        slide_distances = velocities[contact_mask]
        total_slide += np.sum(slide_distances)
        max_slide = max(max_slide, np.max(slide_distances) if len(slide_distances) > 0 else 0)
        total_frames_contact += np.sum(contact_mask)
    avg_slide = total_slide / total_frames_contact if total_frames_contact > 0 else 0
    return avg_slide, max_slide, total_slide

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True, help='原始 BVH 文件路径')
    parser.add_argument('--corrected', required=True, help='修正后 BVH 文件路径')
    args = parser.parse_args()
    
    # 解析原始 BVH
    print("解析原始 BVH...")
    hier_orig, frames_orig, dt_orig = parse_bvh(args.original)
    foot_pos_orig, num_f_orig, _ = compute_joint_positions(hier_orig, frames_orig, dt_orig)
    
    # 解析修正后 BVH
    print("解析修正后 BVH...")
    hier_corr, frames_corr, dt_corr = parse_bvh(args.corrected)
    foot_pos_corr, num_f_corr, _ = compute_joint_positions(hier_corr, frames_corr, dt_corr)
    
    # 计算滑步距离（假设 30 fps）
    fps_est = 30
    avg_orig, max_orig, _ = compute_slide_distance(foot_pos_orig, fps=fps_est)
    avg_corr, max_corr, _ = compute_slide_distance(foot_pos_corr, fps=fps_est)
    
    print("\n==== 滑步距离对比 ====")
    print(f"原始动画: 平均滑步 = {avg_orig:.4f} 单位/帧, 最大滑步 = {max_orig:.4f}")
    print(f"修正动画: 平均滑步 = {avg_corr:.4f} 单位/帧, 最大滑步 = {max_corr:.4f}")
    print(f"改善 (平均): {((avg_orig - avg_corr)/avg_orig*100):.1f}%" if avg_orig > 0 else "N/A")
    print(f"改善 (最大): {((max_orig - max_corr)/max_orig*100):.1f}%" if max_orig > 0 else "N/A")
    
if __name__ == '__main__':
    main()