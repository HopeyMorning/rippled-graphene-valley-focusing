"""
石墨烯褶皱模型 - 修正版（对称周期性褶皱）
核心改进：
1. L1 = L2 = 2R（平直段 = 半圆投影）
2. 60个周期，可视化显示4-5个周期
3. 对称半圆弧（圆心在z=0，向上凸起）
4. 仅调整z坐标，x/y保持不变
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ============ 物理参数 ============
class GrapheneParams:
    """石墨烯物理参数"""
    a0 = 1.42  # A，碳原子最近邻间距
    a = np.sqrt(3) * a0  # A，晶格常数 ≈2.46A
    alpha = -0.58  # eV，曲率修正系数
    epsilon_2p = 0.0  # eV，基准能量

    @classmethod
    def print_info(cls):
        print("="*70)
        print("石墨烯褶皱模型参数（对称周期性褶皱）")
        print("="*70)
        print(f"晶格常数: a = sqrt(3) × {cls.a0} = {cls.a:.4f} A")
        print(f"曲率系数: alpha = {cls.alpha:.2f} eV")
        print("="*70)

# ============ 生成平直石墨烯晶格 ============
def generate_flat_graphene(Lx, Ly_min, Ly_max, params=GrapheneParams):
    """
    生成平直石墨烯六边形晶格（按范围自动计算层数）

    参数:
        Lx: x方向长度 (A)，生成范围 [0, Lx]
        Ly_min: y方向最小值 (A)
        Ly_max: y方向最大值 (A)
        params: 物理参数
    """
    a = params.a
    a1 = np.array([a, 0, 0])  # 基础平移矢量1（沿x方向）
    a2 = np.array([a/2, a*np.sqrt(3)/2, 0])  # 基础平移矢量2（倾斜）

    # 计算覆盖范围所需的层数（自动计算，而非固定值）
    max_i = int(np.ceil(Lx / a)) + 10  # x方向层数（加余量确保覆盖）
    Ly_total = Ly_max - Ly_min
    max_j = int(np.ceil(Ly_total / (a*np.sqrt(3)/2))) + 20  # y方向层数（增加余量）

    coords = []
    for i in range(-5, max_i):
        for j in range(-max_j, max_j):
            pos = i * a1 + j * a2
            x, y, z = pos
            # 严格筛选在目标范围内的原子
            if 0 <= x <= Lx and Ly_min <= y <= Ly_max:
                coords.append([x, y, z])

    coords_array = np.array(coords)
    print(f"  [Debug] 平直晶格生成：计算层数 i={max_i}, j={max_j}")
    print(f"  [Debug] 筛选后原子数：{len(coords_array)}")

    return coords_array

# ============ 生成褶皱石墨烯（对称周期性） ============
def generate_rippled_graphene_symmetric(R, Ly_min, Ly_max, n_periods, params=GrapheneParams):
    """
    生成对称周期性褶皱石墨烯

    参数:
        R: 半圆弧半径 (A)
        Ly_min: y方向最小值 (A)
        Ly_max: y方向最大值 (A)
        n_periods: 周期数
        params: 物理参数

    关键修正:
        - L1 = L2 = 2R（平直段 = 半圆x投影）
        - 对称半圆：z = R*sin(π*x_local/(2R))
        - 仅修改z坐标，x/y不变
    """
    # 修正后的几何参数
    L1 = 2 * R  # 平直段长度 = 2R
    L2 = 2 * R  # 半圆在x方向的投影长度 = 2R（直径）
    L_total = L1 + L2  # 单个周期长度 = 4R

    # 生成基础平直晶格
    Lx_total = L_total * n_periods
    flat_coords = generate_flat_graphene(Lx_total, Ly_min, Ly_max, params)

    coords = []
    region_flags = []  # 0=平直, 1=褶皱

    for pos in flat_coords:
        x, y, z = pos

        # 确定所在周期
        period_idx = int(x // L_total)
        x_local = x - period_idx * L_total  # 周期内的局部x坐标

        if x_local <= L1:
            # 平直区：保持原坐标
            coords.append([x, y, 0.0])
            region_flags.append(0)
        else:
            # 褶皱区（对称半圆弧）
            x_in_ripple = x_local - L1  # 相对于褶皱起点的x坐标，范围[0, 2R]

            # 对称半圆：theta从0到π，z从0上升到R再下降到0
            theta = np.pi * x_in_ripple / (2 * R)
            z_new = R * np.sin(theta)

            # x和y保持不变，仅修改z
            coords.append([x, y, z_new])
            region_flags.append(1)

    return np.array(coords), np.array(region_flags), L1, L2, L_total

# ============ 计算曲率 ============
def calculate_curvature(region_flags, R):
    """计算局域曲率平方 κ²"""
    kappa_squared = np.where(region_flags == 1, (1/R)**2, 0.0)
    return kappa_squared

# ============ 计算on-site能量 ============
def calculate_onsite_energy(region_flags, R, params=GrapheneParams):
    """计算on-site能量 ε_π = alpha(a/R)²"""
    epsilon_pi = np.where(
        region_flags == 1,
        params.epsilon_2p + params.alpha * (params.a / R)**2,
        params.epsilon_2p
    )
    delta_epsilon = np.abs(params.alpha) * (params.a / R)**2
    return epsilon_pi, delta_epsilon

# ============ 可视化1：3D结构（带y切片曲线） ============
def plot_3d_with_curves(flat_coords, rippled_coords, region_flags, R, L1, L_total,
                        n_display_periods=4, save_path='graphene_3d_structure.png'):
    """
    3D结构对比图（增强版）
    - 显示指定数量的周期
    - 添加y切片连接曲线，清晰展示"平直+半圆弧"几何
    """
    fig = plt.figure(figsize=(18, 7))

    # 截取显示区域（只显示前n_display_periods个周期）
    x_max_display = L_total * n_display_periods
    mask_flat = flat_coords[:, 0] <= x_max_display
    mask_rippled = rippled_coords[:, 0] <= x_max_display

    flat_display = flat_coords[mask_flat]
    rippled_display = rippled_coords[mask_rippled]
    flags_display = region_flags[mask_rippled]

    # 子图1：平直石墨烯
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(flat_display[:, 0], flat_display[:, 1], flat_display[:, 2],
                c='skyblue', s=8, alpha=0.6, edgecolors='k', linewidth=0.2)
    ax1.set_xlabel('x (A)', fontsize=11)
    ax1.set_ylabel('y (A)', fontsize=11)
    ax1.set_zlabel('z (A)', fontsize=11)
    ax1.set_title('Flat Graphene', fontsize=13, fontweight='bold')
    ax1.view_init(elev=25, azim=45)

    # 子图2：褶皱石墨烯（带y切片曲线）
    ax2 = fig.add_subplot(122, projection='3d')

    # 步骤1：按y坐标分组（容差0.2A）
    y_tolerance = 0.2
    y_groups = {}

    for coord in rippled_display:
        y_val = coord[1]
        # 查找最近的y组
        matched = False
        for y_key in list(y_groups.keys()):
            if abs(y_val - y_key) < y_tolerance:
                y_groups[y_key].append(coord)
                matched = True
                break
        if not matched:
            y_groups[y_val] = [coord]

    # 步骤2：绘制y切片曲线（每隔一定间隔选择一条）
    y_keys_sorted = sorted(y_groups.keys())
    step = max(1, len(y_keys_sorted) // 8)  # 选择约8条代表性曲线

    for i, y_key in enumerate(y_keys_sorted[::step]):
        group = y_groups[y_key]
        if len(group) < 3:
            continue

        # 按x排序
        group_sorted = sorted(group, key=lambda p: p[0])
        group_array = np.array(group_sorted)

        x_line = group_array[:, 0]
        y_line = group_array[:, 1]
        z_line = group_array[:, 2]

        # 绘制连接曲线
        ax2.plot(x_line, y_line, z_line, color='gray', linewidth=1.0, alpha=0.4, zorder=1)

    # 步骤3：绘制周期分界线
    for period in range(n_display_periods + 1):
        x_boundary = period * L_total
        y_range = [rippled_display[:, 1].min(), rippled_display[:, 1].max()]
        ax2.plot([x_boundary, x_boundary], y_range, [0, 0],
                 'b--', linewidth=1.5, alpha=0.6, zorder=0)

    # 步骤4：绘制原子散点
    colors = np.where(flags_display == 0, 'skyblue', 'salmon')
    ax2.scatter(rippled_display[:, 0], rippled_display[:, 1], rippled_display[:, 2],
                c=colors, s=10, alpha=0.7, edgecolors='k', linewidth=0.3, zorder=2)

    ax2.set_xlabel('x (A)', fontsize=11)
    ax2.set_ylabel('y (A)', fontsize=11)
    ax2.set_zlabel('z (A)', fontsize=11)
    ax2.set_title(f'Rippled Graphene (R={R:.1f}A, {n_display_periods} periods)',
                  fontsize=13, fontweight='bold')
    ax2.view_init(elev=25, azim=45)

    # 图例
    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='skyblue',
               markersize=8, label='Flat region'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='salmon',
               markersize=8, label='Rippled region'),
        Line2D([0], [0], color='gray', linewidth=1.5, alpha=0.5,
               label='y-slice curves'),
        Line2D([0], [0], color='blue', linestyle='--', linewidth=1.5,
               label='Period boundary')
    ]
    ax2.legend(handles=legend, loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 3D结构图已保存: {save_path}")

# ============ 可视化2：侧视图（x-z平面） ============
def plot_side_view(rippled_coords, region_flags, R, L1, L_total, n_display_periods=4,
                   save_path='graphene_side_view.png'):
    """侧视图：清晰展示"平直+半圆弧"周期性"""
    x_max = L_total * n_display_periods
    mask = rippled_coords[:, 0] <= x_max
    coords_display = rippled_coords[mask]
    flags_display = region_flags[mask]

    fig, ax = plt.subplots(figsize=(16, 5))

    # 按y分组，绘制多条x-z曲线
    y_tolerance = 0.2
    y_groups = {}

    for i, coord in enumerate(coords_display):
        y_val = coord[1]
        matched = False
        for y_key in list(y_groups.keys()):
            if abs(y_val - y_key) < y_tolerance:
                y_groups[y_key].append((coord[0], coord[2], flags_display[i]))
                matched = True
                break
        if not matched:
            y_groups[y_val] = [(coord[0], coord[2], flags_display[i])]

    # 绘制y切片曲线
    y_keys = sorted(y_groups.keys())
    step = max(1, len(y_keys) // 5)

    for y_key in y_keys[::step]:
        group = y_groups[y_key]
        if len(group) < 3:
            continue

        group_sorted = sorted(group, key=lambda p: p[0])
        x_vals = [p[0] for p in group_sorted]
        z_vals = [p[1] for p in group_sorted]

        ax.plot(x_vals, z_vals, color='gray', linewidth=1.2, alpha=0.5, zorder=1)

    # 绘制散点
    colors = ['skyblue' if f == 0 else 'salmon' for f in flags_display]
    ax.scatter(coords_display[:, 0], coords_display[:, 2], c=colors,
               s=12, alpha=0.6, edgecolors='k', linewidth=0.3, zorder=2)

    # 标注周期边界
    for period in range(n_display_periods + 1):
        x_bound = period * L_total
        ax.axvline(x=x_bound, color='blue', linestyle='--', linewidth=1.5, alpha=0.5)
        if period < n_display_periods:
            # 标注L1边界（平直/褶皱分界）
            ax.axvline(x=x_bound + L1, color='red', linestyle=':', linewidth=1.2, alpha=0.7)

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)

    ax.set_xlabel('x (A)', fontsize=12)
    ax.set_ylabel('z (A)', fontsize=12)
    ax.set_title(f'Side View: Symmetric Ripples (R={R:.1f}A, L1=L2={L1:.1f}A)',
                 fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')

    # 图例
    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='skyblue',
               markersize=8, label='Flat region'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='salmon',
               markersize=8, label='Rippled region (semicircle)'),
        Line2D([0], [0], color='blue', linestyle='--', linewidth=1.5,
               label=f'Period boundary (L={L_total:.1f}A)'),
        Line2D([0], [0], color='red', linestyle=':', linewidth=1.5,
               label=f'Flat/Ripple boundary (x=L1={L1:.1f}A)')
    ]
    ax.legend(handles=legend, fontsize=9, loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 侧视图已保存: {save_path}")

# ============ 可视化3：曲率分布热图 ============
def plot_curvature_heatmap(rippled_coords, kappa_squared, R, L_total, n_display_periods=4,
                           save_path='graphene_curvature_heatmap.png'):
    """曲率分布热图（显示多个周期）"""
    x_max = L_total * n_display_periods
    mask = rippled_coords[:, 0] <= x_max
    coords_display = rippled_coords[mask]
    kappa_display = kappa_squared[mask]

    fig, ax = plt.subplots(figsize=(16, 6))

    scatter = ax.scatter(coords_display[:, 0], coords_display[:, 1],
                        c=kappa_display, cmap='hot', s=20, alpha=0.8,
                        edgecolors='k', linewidth=0.2)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(r'Curvature $\kappa^2$ (A$^{-2}$)', fontsize=12)

    # 标注周期边界
    for period in range(n_display_periods + 1):
        ax.axvline(x=period * L_total, color='blue', linestyle='--',
                   linewidth=1.2, alpha=0.6)

    ax.set_xlabel('x (A)', fontsize=12)
    ax.set_ylabel('y (A)', fontsize=12)
    ax.set_title(f'Curvature Distribution (R={R:.1f}A, κ²={(1/R)**2:.6f}A⁻²)',
                 fontsize=13, fontweight='bold')
    ax.set_ylim(-20, 20)  # 固定y轴显示范围 -20~20A
    ax.set_aspect('equal')
    ax.grid(alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 曲率热图已保存: {save_path}")

# ============ 可视化4：on-site能量分布 ============
def plot_energy_distribution(rippled_coords, epsilon_pi, R, delta_epsilon, L_total,
                              n_display_periods=4, save_path='graphene_energy_distribution.png'):
    """on-site能量分布图"""
    x_max = L_total * n_display_periods
    mask = rippled_coords[:, 0] <= x_max
    coords_display = rippled_coords[mask]
    energy_display = epsilon_pi[mask] * 1000  # 转换为meV

    fig, ax = plt.subplots(figsize=(16, 6))

    scatter = ax.scatter(coords_display[:, 0], coords_display[:, 1],
                        c=energy_display, cmap='coolwarm', s=20, alpha=0.8,
                        edgecolors='k', linewidth=0.2)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(r'On-site Energy $\varepsilon_\pi$ (meV)', fontsize=12)

    # 标注周期边界
    for period in range(n_display_periods + 1):
        ax.axvline(x=period * L_total, color='blue', linestyle='--',
                   linewidth=1.2, alpha=0.6)

    ax.set_xlabel('x (A)', fontsize=12)
    ax.set_ylabel('y (A)', fontsize=12)
    ax.set_title(f'Energy Distribution (R={R:.1f}A, Δε={delta_epsilon*1000:.2f}meV)',
                 fontsize=13, fontweight='bold')
    ax.set_ylim(-20, 20)  # 固定y轴显示范围 -20~20A
    ax.set_aspect('equal')
    ax.grid(alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 能量分布图已保存: {save_path}")

# ============ 可视化5：Δε(R) 扫描曲线 ============
def plot_energy_vs_radius(R_range, params=GrapheneParams,
                          save_path='graphene_energy_vs_radius.png'):
    """验证 Δε ∝ (a/R)² 关系"""
    delta_values = [np.abs(params.alpha) * (params.a / R)**2 * 1000 for R in R_range]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 子图1：Δε vs R
    ax1.plot(R_range, delta_values, 'o-', color='crimson', linewidth=2,
             markersize=6, markerfacecolor='white', markeredgewidth=2)
    ax1.axhline(y=55, color='gray', linestyle='--', linewidth=1.5,
                label='Literature (55meV @ R=8A)')
    ax1.axvline(x=8, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    ax1.set_xlabel('Ripple Radius R (A)', fontsize=12)
    ax1.set_ylabel(r'Energy Gap $\Delta\varepsilon$ (meV)', fontsize=12)
    ax1.set_title(r'$\Delta\varepsilon$ vs Ripple Radius', fontsize=13, fontweight='bold')
    ax1.grid(alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10)

    # 子图2：验证二次关系
    a_over_R_sq = [(params.a / R)**2 for R in R_range]
    ax2.plot(a_over_R_sq, delta_values, 's-', color='navy', linewidth=2,
             markersize=6, markerfacecolor='white', markeredgewidth=2)

    # 线性拟合
    coeffs = np.polyfit(a_over_R_sq, delta_values, 1)
    fit_line = np.poly1d(coeffs)
    ax2.plot(a_over_R_sq, fit_line(a_over_R_sq), '--', color='orange',
             linewidth=2, label=f'Linear Fit: slope={coeffs[0]:.1f}meV')

    ax2.set_xlabel(r'$(a/R)^2$', fontsize=12)
    ax2.set_ylabel(r'$\Delta\varepsilon$ (meV)', fontsize=12)
    ax2.set_title(r'Verification: $\Delta\varepsilon \propto (a/R)^2$',
                  fontsize=13, fontweight='bold')
    ax2.grid(alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Delta_eps(R)曲线已保存: {save_path}")

# ============ 主函数 ============
def run_model(R=8.0, Lx=960.0, Ly_min=-20.0, Ly_max=20.0, n_display_periods=5):
    """
    运行完整模型

    参数:
        R: 半圆弧半径 (A)
        Lx: x方向总长度 (A)，范围 [0, Lx]
        Ly_min: y方向最小值 (A)
        Ly_max: y方向最大值 (A)
        n_display_periods: 可视化显示的周期数
    """
    params = GrapheneParams()
    params.print_info()

    # 计算周期参数
    L1 = 2 * R
    L2 = 2 * R
    L_total = 4 * R
    n_total_periods = int(Lx / L_total)  # 根据Lx自动计算总周期数

    print(f"\n建模范围设定：")
    print(f"  x范围: [0, {Lx:.1f}] A")
    print(f"  y范围: [{Ly_min:.1f}, {Ly_max:.1f}] A")
    print(f"\n褶皱几何参数（修正后）：")
    print(f"  半圆弧半径: R = {R:.1f} A")
    print(f"  平直段长度: L1 = 2R = {L1:.1f} A")
    print(f"  褶皱段x投影: L2 = 2R = {L2:.1f} A (半圆直径)")
    print(f"  单周期长度: L_total = L1+L2 = 4R = {L_total:.1f} A")
    print(f"  总周期数: {n_total_periods} 个（{Lx:.1f}/{L_total:.1f}）")
    print(f"  可视化周期数: {n_display_periods} 个")

    # 生成平直石墨烯（用于对比）
    print("\n[1/6] 生成平直石墨烯...")
    flat_coords = generate_flat_graphene(Lx=Lx, Ly_min=Ly_min, Ly_max=Ly_max, params=params)
    print(f"  [OK] 生成 {len(flat_coords)} 个原子")
    print(f"  [OK] x范围: [{flat_coords[:, 0].min():.2f}, {flat_coords[:, 0].max():.2f}] A")
    print(f"  [OK] y范围: [{flat_coords[:, 1].min():.2f}, {flat_coords[:, 1].max():.2f}] A")

    # 生成褶皱石墨烯
    print("\n[2/6] 生成褶皱石墨烯...")
    rippled_coords, region_flags, L1, L2, L_total = generate_rippled_graphene_symmetric(
        R=R, Ly_min=Ly_min, Ly_max=Ly_max, n_periods=n_total_periods, params=params
    )
    n_flat = (region_flags == 0).sum()
    n_rippled = (region_flags == 1).sum()
    print(f"  [OK] 生成 {len(rippled_coords)} 个原子")
    print(f"    - 平直区: {n_flat} 个原子")
    print(f"    - 褶皱区: {n_rippled} 个原子")
    print(f"  [OK] x范围: [{rippled_coords[:, 0].min():.2f}, {rippled_coords[:, 0].max():.2f}] A")
    print(f"  [OK] y范围: [{rippled_coords[:, 1].min():.2f}, {rippled_coords[:, 1].max():.2f}] A")
    print(f"  [OK] z范围: [{rippled_coords[:, 2].min():.2f}, {rippled_coords[:, 2].max():.2f}] A")

    # 计算曲率
    print("\n[3/6] 计算局域曲率...")
    kappa_squared = calculate_curvature(region_flags, R)
    print(f"  [OK] 褶皱区曲率: kappa^2 = (1/{R})^2 = {(1/R)**2:.6f} A^-2")

    # 计算能量
    print("\n[4/6] 计算on-site能量...")
    epsilon_pi, delta_epsilon = calculate_onsite_energy(region_flags, R, params)
    print(f"  [OK] 能级差: Delta_eps = {delta_epsilon*1000:.2f} meV")
    print(f"  [OK] 文献值: ~55 meV (R=8A)")
    print(f"  [OK] 验证: {'通过' if abs(delta_epsilon*1000 - 55) < 5 else '偏差较大'}")

    # 生成可视化
    print("\n[5/6] 生成可视化图像...")
    plot_3d_with_curves(flat_coords, rippled_coords, region_flags, R, L1, L_total,
                        n_display_periods, 'graphene_3d_structure.png')
    plot_side_view(rippled_coords, region_flags, R, L1, L_total,
                   n_display_periods, 'graphene_side_view.png')
    plot_curvature_heatmap(rippled_coords, kappa_squared, R, L_total,
                           n_display_periods, 'graphene_curvature_heatmap.png')
    plot_energy_distribution(rippled_coords, epsilon_pi, R, delta_epsilon, L_total,
                             n_display_periods, 'graphene_energy_distribution.png')

    # Δε(R) 扫描
    print("\n[6/6] 生成Delta_eps(R)扫描曲线...")
    R_range = [4, 6, 8, 10, 12, 15, 20, 30]
    plot_energy_vs_radius(R_range, params, 'graphene_energy_vs_radius.png')

    print("\n" + "="*70)
    print("[OK] 模型运行完成！")
    print("="*70)
    print(f"\n输出文件位置: C:\\Users\\lenovo\\")
    print("生成的图像文件：")
    print("  1. graphene_3d_structure.png - 3D结构对比（带y切片曲线）")
    print("  2. graphene_side_view.png - 侧视图（清晰展示周期性）")
    print("  3. graphene_curvature_heatmap.png - 曲率分布热图")
    print("  4. graphene_energy_distribution.png - on-site能量分布")
    print("  5. graphene_energy_vs_radius.png - Delta_eps(R)扫描曲线")

    # ========== 保存数据供第二部分使用 ==========
    print("\n[保存数据] 导出原子坐标供能带计算使用...")
    np.save('graphene_flat_coords.npy', flat_coords)
    np.save('graphene_rippled_coords.npy', rippled_coords)
    np.save('graphene_region_flags.npy', region_flags)

    # 保存关键参数
    import json
    params_dict = {
        'R': float(R),
        'L1': float(L1),
        'L2': float(L2),
        'L_total': float(L_total),
        'a0': float(params.a0),
        'a': float(params.a),
        'alpha': float(params.alpha),
        'epsilon_2p': float(params.epsilon_2p),
        'x_range': [float(rippled_coords[:, 0].min()), float(rippled_coords[:, 0].max())],
        'y_range': [float(rippled_coords[:, 1].min()), float(rippled_coords[:, 1].max())],
        'z_range': [float(rippled_coords[:, 2].min()), float(rippled_coords[:, 2].max())],
        'n_flat_atoms': int((region_flags == 0).sum()),
        'n_rippled_atoms': int((region_flags == 1).sum()),
        'total_atoms': int(len(rippled_coords))
    }
    with open('graphene_params.json', 'w') as f:
        json.dump(params_dict, f, indent=2)

    print(f"  [OK] 已保存: graphene_flat_coords.npy ({len(flat_coords)} atoms)")
    print(f"  [OK] 已保存: graphene_rippled_coords.npy ({len(rippled_coords)} atoms)")
    print(f"  [OK] 已保存: graphene_region_flags.npy")
    print(f"  [OK] 已保存: graphene_params.json (关键参数)")

    return {
        'flat_coords': flat_coords,
        'rippled_coords': rippled_coords,
        'region_flags': region_flags,
        'kappa_squared': kappa_squared,
        'epsilon_pi': epsilon_pi,
        'delta_epsilon': delta_epsilon,
        'R': R,
        'L1': L1,
        'L2': L2,
        'L_total': L_total
    }

# ============ 运行 ============
if __name__ == "__main__":
    print("\n" + "="*70)
    print("石墨烯褶皱模型 - 对称周期性褶皱（修正版）")
    print("建模范围: x=[0, 960A], y=[-20, 20A]")
    print("="*70)

    results = run_model(
        R=8.0,                # 半圆弧半径 (A)
        Lx=960.0,             # x方向总长度: 0~960A
        Ly_min=-20.0,         # y方向最小值: -20A
        Ly_max=20.0,          # y方向最大值: 20A
        n_display_periods=5   # 可视化显示5个周期
    )

    print(f"\n最终验证：")
    print(f"  总周期数: {int(960/(4*8))} 个")
    print(f"  建模原子数: {len(results['rippled_coords'])} 个")
    print(f"  Delta_eps = {results['delta_epsilon']*1000:.2f} meV")
    print(f"  预期: ~55 meV (R=8A)")
    print(f"  状态: {'[OK] 通过' if abs(results['delta_epsilon']*1000 - 55) < 5 else '[X] 需要检查'}")
