"""
高级点云分析和可视化工具
功能：
1. 查看点云详细统计信息
2. 对点云进行降采样、去噪等处理
3. 保存处理后的点云
"""

import open3d as o3d
import numpy as np
import sys
import os

def analyze_pointcloud(filename):
    """详细分析点云"""
    print(f"\n{'='*60}")
    print(f"分析点云: {filename}")
    print(f"{'='*60}")
    
    if not os.path.exists(filename):
        print(f"[ERROR] 文件不存在: {filename}")
        return None
    
    pcd = o3d.io.read_point_cloud(filename)
    
    if len(pcd.points) == 0:
        print("[ERROR] 点云为空!")
        return None
    
    points = np.asarray(pcd.points)
    
    # 基本信息
    print(f"\n📊 基本信息:")
    print(f"  点数量: {len(points):,}")
    print(f"  有颜色: {'是' if pcd.has_colors() else '否'}")
    print(f"  有法向量: {'是' if pcd.has_normals() else '否'}")
    
    # 空间范围
    min_bound = pcd.get_min_bound()
    max_bound = pcd.get_max_bound()
    extent = max_bound - min_bound
    center = pcd.get_center()
    
    print(f"\n📐 空间信息:")
    print(f"  中心点: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
    print(f"  最小边界: [{min_bound[0]:.3f}, {min_bound[1]:.3f}, {min_bound[2]:.3f}]")
    print(f"  最大边界: [{max_bound[0]:.3f}, {max_bound[1]:.3f}, {max_bound[2]:.3f}]")
    print(f"  尺寸 (X×Y×Z): {extent[0]:.3f} × {extent[1]:.3f} × {extent[2]:.3f} 米")
    
    # 点密度
    if len(points) > 1:
        distances = pcd.compute_nearest_neighbor_distance()
        avg_distance = np.mean(distances)
        print(f"\n🔍 密度信息:")
        print(f"  平均点间距: {avg_distance:.4f} 米")
        print(f"  估计点密度: {1/(avg_distance**3):.2f} 点/立方米")
    
    # 颜色信息
    if pcd.has_colors():
        colors = np.asarray(pcd.colors)
        print(f"\n🎨 颜色信息:")
        print(f"  R 范围: [{colors[:,0].min():.3f}, {colors[:,0].max():.3f}]")
        print(f"  G 范围: [{colors[:,1].min():.3f}, {colors[:,1].max():.3f}]")
        print(f"  B 范围: [{colors[:,2].min():.3f}, {colors[:,2].max():.3f}]")
    
    return pcd

def process_and_view(filename, downsample=False, remove_outliers=False):
    """处理并查看点云"""
    pcd = o3d.io.read_point_cloud(filename)
    
    if len(pcd.points) == 0:
        print("[ERROR] 点云为空!")
        return
    
    original_count = len(pcd.points)
    geometries = []
    
    # 添加坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    geometries.append(coord_frame)
    
    # 处理点云
    if downsample:
        print("[INFO] 降采样中...")
        pcd = pcd.voxel_down_sample(voxel_size=0.01)  # 1cm体素
        print(f"[INFO] 降采样: {original_count:,} -> {len(pcd.points):,} 点")
    
    if remove_outliers:
        print("[INFO] 去除离群点...")
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"[INFO] 去噪后: {len(pcd.points):,} 点")
    
    # 计算法向量以获得更好的渲染效果
    if not pcd.has_normals():
        print("[INFO] 计算法向量...")
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
    
    geometries.append(pcd)
    
    # 可视化
    print("\n[INFO] 显示处理后的点云...")
    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"Processed - {os.path.basename(filename)}",
        width=1280,
        height=720,
        point_show_normal=False
    )
    
    # 询问是否保存
    save = input("\n是否保存处理后的点云? (y/n): ").strip().lower()
    if save == 'y':
        base_name = os.path.splitext(filename)[0]
        output_name = f"{base_name}_processed.ply"
        o3d.io.write_point_cloud(output_name, pcd)
        print(f"[INFO] 已保存到: {output_name}")

def compare_pointclouds(file1, file2):
    """对比两个点云"""
    print(f"\n{'='*60}")
    print("对比两个点云")
    print(f"{'='*60}")
    
    pcd1 = o3d.io.read_point_cloud(file1)
    pcd2 = o3d.io.read_point_cloud(file2)
    
    # 给两个点云上色以便区分
    pcd1.paint_uniform_color([1, 0.706, 0])  # 橙色
    pcd2.paint_uniform_color([0, 0.651, 0.929])  # 蓝色
    
    print(f"\n点云1 ({os.path.basename(file1)}): {len(pcd1.points):,} 点 [橙色]")
    print(f"点云2 ({os.path.basename(file2)}): {len(pcd2.points):,} 点 [蓝色]")
    
    # 添加坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    
    o3d.visualization.draw_geometries(
        [pcd1, pcd2, coord_frame],
        window_name="Point Cloud Comparison",
        width=1280,
        height=720
    )

def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  python advanced_view.py <file.ply>                    # 查看并分析")
        print("  python advanced_view.py <file.ply> --process          # 处理并查看")
        print("  python advanced_view.py <file1.ply> <file2.ply>       # 对比两个点云")
        print("\n选项:")
        print("  --downsample     降采样")
        print("  --denoise        去噪")
        print("  --process        降采样+去噪")
        return
    
    filename = sys.argv[1]
    
    # 对比模式
    if len(sys.argv) >= 3 and not sys.argv[2].startswith('--'):
        compare_pointclouds(sys.argv[1], sys.argv[2])
        return
    
    # 分析点云
    pcd = analyze_pointcloud(filename)
    if pcd is None:
        return
    
    # 处理模式
    if '--process' in sys.argv or '--downsample' in sys.argv or '--denoise' in sys.argv:
        downsample = '--downsample' in sys.argv or '--process' in sys.argv
        denoise = '--denoise' in sys.argv or '--process' in sys.argv
        process_and_view(filename, downsample=downsample, remove_outliers=denoise)
    else:
        # 简单查看
        print("\n[INFO] 显示原始点云...")
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        o3d.visualization.draw_geometries(
            [pcd, coord_frame],
            window_name=f"Point Cloud - {os.path.basename(filename)}",
            width=1280,
            height=720
        )

if __name__ == "__main__":
    main()
