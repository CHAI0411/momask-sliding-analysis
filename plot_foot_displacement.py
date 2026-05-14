import numpy as np
import matplotlib.pyplot as plt
import argparse
from calc_slide_v3 import BVHParser, compute_slide_distance  # Reference to your previous script

def plot_foot_displacement(bvh_path, output_name):
    """
    Plot foot joint displacement over time
    bvh_path: BVH file path
    output_name: Output image filename
    """
    # Parse BVH file
    bvh = BVHParser(bvh_path)
    # Compute world coordinates
    world_pos = bvh.compute_world_positions()
    
    # Select a foot (e.g., left foot, modify as needed)
    foot_joint = 'LeftFoot'  # or 'RightFoot'
    if foot_joint not in world_pos:
        # If specified joint not found, try other common names
        possible_names = ['LeftFoot', 'RightFoot', 'LeftLeg', 'RightLeg']
        for name in possible_names:
            if name in world_pos:
                foot_joint = name
                break
        else:
            print("Error: Foot joint not found.")
            return
    
    # Extract displacement data
    positions = world_pos[foot_joint]  # (T, 3)
    displacements = np.linalg.norm(np.diff(positions, axis=0), axis=1)  # displacement per frame
    
    # Create time axis (assume 20fps, frame rate can be read from BVH, here default)
    fps = 20
    time = np.arange(len(displacements)) / fps  # convert frames to seconds
    
    # Plot line chart
    plt.figure(figsize=(10, 6))
    plt.plot(time, displacements, label=f"{foot_joint} Displacement", color='blue', linewidth=1.5)
    plt.axhline(y=0.05, color='red', linestyle='--', label='Sliding Threshold')  # slide threshold line
    
    # Set axis labels and title
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Displacement (units/frame)', fontsize=12)
    plt.title(f'Foot Displacement Over Time for {bvh_path.split("/")[-1]}', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save image (high resolution, suitable for papers)
    plt.savefig(f"{output_name}.png", dpi=300, bbox_inches='tight')
    print(f"Image saved as: {output_name}.png")
    # Optional: display image
    # plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot foot displacement line chart')
    parser.add_argument('--bvh', required=True, help='BVH file path')
    parser.add_argument('--out', required=True, help='Output image filename (without extension)')
    args = parser.parse_args()
    
    plot_foot_displacement(args.bvh, args.out)