import numpy as np
import matplotlib.pyplot as plt
import argparse
from calc_slide_v3 import BVHParser, compute_slide_distance  # 引用你之前的脚本

def plot_foot_displacement(bvh_path, output_name):
    """
    绘制脚部关节随时间变化的位移曲线
    bvh_path: BVH文件路径
    output_name: 输出图片文件名
    """
    # 解析BVH文件
    bvh = BVHParser(bvh_path)
    # 计算世界坐标
    world_pos = bvh.compute_world_positions()
    
    # 选择一只脚（例如左脚，你可以根据需要修改）
    foot_joint = 'LeftFoot'  # 或是 'RightFoot'
    if foot_joint not in world_pos:
        # 如果找不到指定关节，尝试其他常用名称
        possible_names = ['LeftFoot', 'RightFoot', 'LeftLeg', 'RightLeg']
        for name in possible_names:
            if name in world_pos:
                foot_joint = name
                break
        else:
            print("错误: 未找到脚部关节。")
            return
    
    # 提取位移数据
    positions = world_pos[foot_joint]  # (T, 3)
    displacements = np.linalg.norm(np.diff(positions, axis=0), axis=1)  # 计算每帧位移
    
    # 创建时间轴（假设20fps，帧率可从BVH中读取，此处默认）
    fps = 20
    time = np.arange(len(displacements)) / fps  # 帧数转换为秒
    
    # 绘制折线图
    plt.figure(figsize=(10, 6))
    plt.plot(time, displacements, label=f"{foot_joint} Displacement", color='blue', linewidth=1.5)
    plt.axhline(y=0.05, color='red', linestyle='--', label='Sliding Threshold')  # 滑步阈值线
    
    # 设置坐标轴标签和标题
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Displacement (units/frame)', fontsize=12)
    plt.title(f'Foot Displacement Over Time for {bvh_path.split("/")[-1]}', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 保存图片（高分辨率，适合论文使用）
    plt.savefig(f"{output_name}.png", dpi=300, bbox_inches='tight')
    print(f"图片已保存为: {output_name}.png")
    # 可选：显示图片
    # plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='绘制脚部位移折线图')
    parser.add_argument('--bvh', required=True, help='BVH文件路径')
    parser.add_argument('--out', required=True, help='输出图片文件名（不含后缀）')
    args = parser.parse_args()
    
    plot_foot_displacement(args.bvh, args.out)