import numpy as np
import argparse
import re
from collections import OrderedDict

class BVHParser:
    def __init__(self, filepath):
        self.filepath = filepath
        self.joints = OrderedDict()
        self.root = None
        self.frames = []
        self.frame_time = 0.0
        self.parse()

    def parse(self):
        with open(self.filepath, 'r') as f:
            lines = f.readlines()
        i = 0
        stack = []
        current_joint = None
        motion_start_idx = 0
        num_frames = 0

        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            if line.startswith('ROOT') or line.startswith('JOINT'):
                parts = line.split()
                name = parts[1]
                parent = current_joint
                self.joints[name] = {'parent': parent, 'offset': None, 'channels': [], 'children': []}
                if parent is not None:
                    self.joints[parent]['children'].append(name)
                else:
                    self.root = name
                current_joint = name
                stack.append(name)
                i += 1
            elif line.startswith('End Site'):
                # Create a virtual joint
                name = current_joint + '_end'
                self.joints[name] = {'parent': current_joint, 'offset': None, 'channels': [], 'children': []}
                self.joints[current_joint]['children'].append(name)
                # Skip '{'
                i += 1
                # Skip offset line
                i += 1
                # Skip '}'
                i += 1
            elif line.startswith('OFFSET'):
                offset = tuple(map(float, line.split()[1:]))
                self.joints[current_joint]['offset'] = offset
                i += 1
            elif line.startswith('CHANNELS'):
                parts = line.split()
                num = int(parts[1])
                channels = parts[2:2+num]
                self.joints[current_joint]['channels'] = channels
                i += 1
            elif line.startswith('Frames:'):
                num_frames = int(line.split()[1])
                i += 1
            elif line.startswith('Frame Time:'):
                self.frame_time = float(line.split()[2])
                i += 1
            elif line.startswith('MOTION'):
                motion_start_idx = i + 1
                break
            else:
                i += 1

        # Read frame data
        for j in range(motion_start_idx, len(lines)):
            line = lines[j].strip()
            if not line:
                continue
            # Prevent accidentally reading non-numeric lines
            if line.startswith('Frames') or line.startswith('Frame') or line.startswith('MOTION'):
                continue
            try:
                vals = list(map(float, line.split()))
                self.frames.append(vals)
            except ValueError:
                # Ignore lines that cannot be converted
                continue
        self.frames = np.array(self.frames)

    def get_joint_names(self):
        return list(self.joints.keys())

    def compute_world_positions(self):
        """Compute world coordinates for each joint per frame via forward kinematics."""
        num_frames = self.frames.shape[0]
        # Build channel index mapping
        joint_channel_map = {}
        ch_idx = 0
        ordered_joints = list(self.joints.keys())
        for joint in ordered_joints:
            nch = len(self.joints[joint]['channels'])
            joint_channel_map[joint] = (ch_idx, nch)
            ch_idx += nch

        # Prepare root joint world coordinates
        root = self.root
        root_offset = np.array(self.joints[root]['offset'] if self.joints[root]['offset'] else (0,0,0))
        root_ch_start, root_ch_len = joint_channel_map[root]
        root_channels = self.joints[root]['channels']
        # Extract root translation
        root_trans = np.zeros((num_frames, 3))
        for i, ch in enumerate(root_channels):
            if 'Xposition' in ch:
                root_trans[:, 0] = self.frames[:, root_ch_start + i]
            elif 'Yposition' in ch:
                root_trans[:, 1] = self.frames[:, root_ch_start + i]
            elif 'Zposition' in ch:
                root_trans[:, 2] = self.frames[:, root_ch_start + i]

        # Get static offsets for all joints
        local_offsets = {}
        for j in self.joints:
            off = np.array(self.joints[j]['offset'] if self.joints[j]['offset'] else (0,0,0))
            local_offsets[j] = off

        # Build a hierarchical order (BFS ensures parent first)
        from collections import deque
        order = []
        q = deque([root])
        while q:
            j = q.popleft()
            order.append(j)
            for child in self.joints[j]['children']:
                q.append(child)

        # Store world coordinates
        world_pos = {j: np.zeros((num_frames, 3)) for j in self.joints}
        # Root world position (root offset + root translation)
        world_pos[root] = root_trans + root_offset

        # Compute transformation per frame
        for f in range(num_frames):
            # Store local transformation matrices (4x4)
            local_mat = {}
            for j in self.joints:
                start, nch = joint_channel_map[j]
                channels = self.joints[j]['channels']
                tx=ty=tz=0.0
                rx=ry=rz=0.0
                for idx, ch in enumerate(channels):
                    val = self.frames[f, start+idx]
                    if ch == 'Xposition': tx = val
                    elif ch == 'Yposition': ty = val
                    elif ch == 'Zposition': tz = val
                    elif ch == 'Xrotation': rx = val
                    elif ch == 'Yrotation': ry = val
                    elif ch == 'Zrotation': rz = val
                # Local translation (channel translation + static offset)
                trans = np.array([tx, ty, tz]) + local_offsets[j]
                # Rotation matrix (ZXY order, common in BVH)
                rx_rad = np.radians(rx)
                ry_rad = np.radians(ry)
                rz_rad = np.radians(rz)
                Rx = np.array([[1,0,0],[0,np.cos(rx_rad),-np.sin(rx_rad)],[0,np.sin(rx_rad),np.cos(rx_rad)]])
                Ry = np.array([[np.cos(ry_rad),0,np.sin(ry_rad)],[0,1,0],[-np.sin(ry_rad),0,np.cos(ry_rad)]])
                Rz = np.array([[np.cos(rz_rad),-np.sin(rz_rad),0],[np.sin(rz_rad),np.cos(rz_rad),0],[0,0,1]])
                R = Rz @ Rx @ Ry   # ZXY
                mat = np.eye(4)
                mat[:3,:3] = R
                mat[:3,3] = trans
                local_mat[j] = mat

            # Accumulate global transformation
            global_mat = {}
            for j in order:
                if j == root:
                    global_mat[j] = local_mat[j]
                else:
                    parent = self.joints[j]['parent']
                    global_mat[j] = global_mat[parent] @ local_mat[j]
                world_pos[j][f] = global_mat[j][:3,3]

        return world_pos

def compute_slide_distance(world_pos, foot_joint_names, threshold=0.05, frame_time=1/30):
    """Calculate slide distance: sum of displacement when foot contacts ground."""
    total_slide = 0.0
    max_slide = 0.0
    total_contact = 0
    for joint in foot_joint_names:
        if joint not in world_pos:
            continue
        pos = world_pos[joint]
        if pos.shape[0] < 2:
            continue
        disp = np.linalg.norm(np.diff(pos, axis=0), axis=1)  # displacement per frame
        contact = disp < threshold
        if np.any(contact):
            total_slide += np.sum(disp[contact])
            max_slide = max(max_slide, np.max(disp[contact]))
            total_contact += np.sum(contact)
    avg_slide = total_slide / total_contact if total_contact > 0 else 0
    return avg_slide, max_slide, total_slide, total_contact

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True)
    parser.add_argument('--corrected', required=True)
    parser.add_argument('--foot_joints', default='', help='Manually specify foot joints, comma-separated')
    parser.add_argument('--threshold', type=float, default=0.05)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    print("Parsing original BVH...")
    bvh_orig = BVHParser(args.original)
    if args.debug:
        print("Original joint list:", bvh_orig.get_joint_names())
    print("Parsing corrected BVH...")
    bvh_corr = BVHParser(args.corrected)
    if args.debug:
        print("Corrected joint list:", bvh_corr.get_joint_names())

    # Determine foot joints
    if args.foot_joints:
        foot_joints = [j.strip() for j in args.foot_joints.split(',')]
    else:
        common = ['Foot', 'foot', 'Ankle', 'Toe', 'Heel', 'Ball']
        all_joints = bvh_orig.get_joint_names()
        foot_joints = []
        for j in all_joints:
            for kw in common:
                if kw in j:
                    foot_joints.append(j)
                    break
        foot_joints = list(set(foot_joints))

    if not foot_joints:
        print("Error: No foot joints found, please specify with --foot_joints (e.g., --foot_joints lFoot,rFoot)")
        return
    print("Using foot joints:", foot_joints)

    print("Computing world coordinates...")
    world_orig = bvh_orig.compute_world_positions()
    world_corr = bvh_corr.compute_world_positions()

    avg_orig, max_orig, _, _ = compute_slide_distance(world_orig, foot_joints, args.threshold, bvh_orig.frame_time)
    avg_corr, max_corr, _, _ = compute_slide_distance(world_corr, foot_joints, args.threshold, bvh_corr.frame_time)

    print("\n==== Slide Distance Comparison ====")
    print(f"Original: avg={avg_orig:.6f} units/frame, max={max_orig:.6f}")
    print(f"Corrected: avg={avg_corr:.6f} units/frame, max={max_corr:.6f}")
    if avg_orig > 0:
        print(f"Improvement (avg): {(avg_orig-avg_corr)/avg_orig*100:.1f}%")
    if max_orig > 0:
        print(f"Improvement (max): {(max_orig-max_corr)/max_orig*100:.1f}%")

if __name__ == '__main__':
    main()