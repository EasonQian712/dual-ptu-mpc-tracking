"""
点云查看工具 - 用于查看保存的.ply点云文件
使用方法:
    python view_pointcloud.py pointcloud_merged_00.ply
    或者直接运行会显示所有可用的点云文件供选择
"""

import open3d as o3d
import sys
import os
from pathlib import Path

def list_pointcloud_files():
    """列出当前目录下所有的.ply文件"""
    current_dir = Path.cwd()
    ply_files = sorted(list(current_dir.glob("*.ply")))
    return ply_files

def view_pointcloud(filename):
    """查看点云文件"""
    if not os.path.exists(filename):
        print(f"[ERROR] 文件不存在: {filename}")
        return
    
    print(f"[INFO] 正在加载点云: {filename}")
    pcd = o3d.io.read_point_cloud(filename)
    
    if len(pcd.points) == 0:
        print("[ERROR] 点云为空!")
        return
    
    print(f"[INFO] 点云包含 {len(pcd.points)} 个点")
    print(f"[INFO] 点云边界: {pcd.get_min_bound()} 到 {pcd.get_max_bound()}")
    
    # 显示点云统计信息
    if pcd.has_colors():
        print("[INFO] 点云包含颜色信息")
    if pcd.has_normals():
        print("[INFO] 点云包含法向量信息")
    
    # 创建可视化窗口
    print("\n[INFO] 打开可视化窗口...")
    print("[INFO] 操作提示:")
    print("  - 鼠标左键拖动: 旋转")
    print("  - 鼠标右键拖动: 平移")
    print("  - 滚轮: 缩放")
    print("  - 按 'H' 键: 显示帮助")
    print("  - 按 'Q' 或 'ESC' 键: 退出\n")
    
    # 显示点云
    o3d.visualization.draw_geometries(
        [pcd],
        window_name=f"Point Cloud Viewer - {filename}",
        width=1024,
        height=768,
        left=50,
        top=50,
        point_show_normal=False
    )

def view_multiple_pointclouds(filenames):
    """同时查看多个点云文件（用不同颜色区分）"""
    pcds = []
    colors = [
        [1, 0, 0],  # 红色
        [0, 1, 0],  # 绿色
        [0, 0, 1],  # 蓝色
        [1, 1, 0],  # 黄色
        [1, 0, 1],  # 品红
        [0, 1, 1],  # 青色
    ]
    
    for i, filename in enumerate(filenames):
        if not os.path.exists(filename):
            print(f"[WARN] 文件不存在，跳过: {filename}")
            continue
        
        print(f"[INFO] 正在加载: {filename}")
        pcd = o3d.io.read_point_cloud(filename)
        
        if len(pcd.points) == 0:
            print(f"[WARN] 点云为空，跳过: {filename}")
            continue
        
        # 如果点云没有颜色，给它上色以便区分
        if not pcd.has_colors():
            pcd.paint_uniform_color(colors[i % len(colors)])
        
        pcds.append(pcd)
        print(f"[INFO] {filename}: {len(pcd.points)} 个点")
    
    if len(pcds) == 0:
        print("[ERROR] 没有有效的点云可显示")
        return
    
    print(f"\n[INFO] 同时显示 {len(pcds)} 个点云")
    o3d.visualization.draw_geometries(
        pcds,
        window_name="Multi Point Cloud Viewer",
        width=1024,
        height=768
    )

def main():
    if len(sys.argv) > 1:
        # 命令行参数模式
        if len(sys.argv) == 2:
            # 查看单个点云
            view_pointcloud(sys.argv[1])
        else:
            # 查看多个点云
            view_multiple_pointclouds(sys.argv[1:])
    else:
        # 交互模式 - 循环显示菜单，可以连续查看多个文件
        while True:
            ply_files = list_pointcloud_files()
            
            if len(ply_files) == 0:
                print("[ERROR] 当前目录下没有找到.ply文件")
                print(f"[INFO] 当前目录: {Path.cwd()}")
                return
            
            print("\n" + "=" * 60)
            print("可用的点云文件:")
            print("=" * 60)
            for i, file in enumerate(ply_files, 1):
                size = file.stat().st_size / 1024  # KB
                print(f"  [{i}] {file.name} ({size:.1f} KB)")
            print("=" * 60)
            print(f"  [A] 查看所有点云（同时显示）")
            print(f"  [M] 查看所有merged点云")
            print(f"  [Q] 退出")
            print("=" * 60)
        
            choice = input("\n请选择要查看的文件 (输入序号或选项): ").strip().upper()
            
            if choice == 'Q':
                print("[INFO] 退出程序")
                break
            elif choice == 'A':
                view_multiple_pointclouds([str(f) for f in ply_files])
            elif choice == 'M':
                merged_files = [str(f) for f in ply_files if 'merged' in f.name]
                if merged_files:
                    view_multiple_pointclouds(merged_files)
                else:
                    print("[ERROR] 没有找到merged点云文件")
            else:
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(ply_files):
                        view_pointcloud(str(ply_files[idx]))
                    else:
                        print("[ERROR] 无效的序号")
                except ValueError:
                    print("[ERROR] 无效的输入")
            
            # 查看完一个文件后，继续显示菜单

if __name__ == "__main__":
    main()
