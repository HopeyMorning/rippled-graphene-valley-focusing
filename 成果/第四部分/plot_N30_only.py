import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# ====================== 全局参数（严格匹配Pudlak 2024价带区）======================
a = 2.46  # Å
alpha_abs = 0.58  # eV（取绝对值）
gamma0 = 2.7  # eV（文献固定值）
gamma_val = np.sqrt(3) * gamma0 * a / 2  # ≈5.752 eV·Å
t = 1.0  # 无损耗，强制理想条件
# 核心修正1：超晶格长度改为文献的10a（≈24.6Å），放大N的相位影响
L = 10 * a  # 替换原16Å，匹配文献特征长度
L_F = L
L_C = L
# 核心修正2：ky取绝对范围（覆盖delta_ky），后续归一化为ky/kF
ky_abs_range = np.linspace(-0.01, 0.01, 5000)  # 绝对ky范围（Å⁻¹）

# ====================== 核心函数：超晶格透射率（价带区，E=ε/2）======================
def calculate_superlattice_transmission(R, N, valley):
    """
    价带区（E=ε/2）超晶格透射率计算，匹配文献图5/6
    valley: 'K' / 'K_prime'
    返回：归一化ky（ky/kF）、透射率T、delta_ky、kF
    """
    # 1. 计算ε（曲率诱导能隙）
    eps = alpha_abs * (a / R) ** 2  # eV

    # 2. 价带区E=ε/2（文献明确设置）
    E = eps / 2  # 关键：价带区，|ε-E|=ε/2，kF与delta_ky同量级

    # 3. delta_ky（K/K'反向，armchair边界）
    delta_ky_base = (1 / (6 * np.sqrt(3) * a)) * (a / R) ** 2
    delta_ky = -delta_ky_base if valley == 'K' else delta_ky_base

    # 4. 价带区kF（文献Eq.38）
    kF = (eps - E) / gamma_val  # |ε-E|=ε/2，kF≈0.00478 Å⁻¹（R=8Å）

    T_list = []
    ky_norm_list = []  # 归一化ky（ky/kF）
    for ky_abs in ky_abs_range:
        # 跳过超出kF有效范围的点（避免分母为0）
        if abs(ky_abs) > kF * 1.2:
            continue

        # 计算归一化ky（核心：x轴改为ky/kF，匹配文献）
        ky_norm = ky_abs / kF
        ky_norm_list.append(ky_norm)

        # 平面区波矢（能量守恒，价带区）
        kx_sq = kF**2 - ky_abs**2
        if kx_sq < 0:
            T_list.append(0.0)
            continue
        kx = np.sqrt(kx_sq)

        # 褶皱区波矢（叠加delta_ky）
        kappa_y = ky_abs + delta_ky
        kappa_x_sq = (E / gamma_val) ** 2 - kappa_y**2
        if kappa_x_sq < 0:
            T_list.append(0.0)
            continue
        kappa_x = np.sqrt(kappa_x_sq)

        # 5. 核心修正3：相位项从+改为-（价带区波矢符号相反）
        phase = N * (kx * L_F - kappa_x * L_C)  # 关键：+→-，修正干涉条件

        # 6. 文献简化Fabry-Perot公式（仅m=0主峰）
        sin_term = np.sin(phase / 2) ** 2
        # 核心修正4：强制共振点T=1（消除数值误差，确保主峰为极大值）
        if sin_term < 1e-10:  # 共振条件：sin(phase/2)=0
            T = 1.0
        else:
            denominator = 1 + 4 * sin_term / (1 - (ky_abs/kF) ** 2 + 1e-6)  # 加小值避免除0
            T = 1 / denominator
        T = np.clip(T, 0, 1)  # 限制0-1

        T_list.append(T)

    return np.array(ky_norm_list), np.array(T_list), delta_ky, kF

# ====================== 绘制图5（仅N=30）======================
def plot_fig5_N30_only():
    R = 8  # 文献图5固定R=8Å
    N = 30  # 只画N=30
    color = '#2ca02c'

    plt.figure(figsize=(10, 6))

    # K谷
    ky_norm_K, T_K, delta_ky_K, kF_K = calculate_superlattice_transmission(R, N, 'K')
    # 计算K谷峰值的归一化位置（验证是否为delta_ky/kF）
    peak_idx_K = np.argmax(T_K)
    peak_ky_norm_K = ky_norm_K[peak_idx_K] if len(ky_norm_K) > 0 else 0
    peak_T_K = np.max(T_K) if len(T_K) > 0 else 0
    plt.plot(ky_norm_K, T_K, color=color, linewidth=2.5,
             label=f'N={N} (K valley, peak x={peak_ky_norm_K:.2f}, T={peak_T_K:.3f})')

    # K'谷
    ky_norm_Kp, T_Kp, delta_ky_Kp, kF_Kp = calculate_superlattice_transmission(R, N, 'K_prime')
    peak_idx_Kp = np.argmax(T_Kp)
    peak_ky_norm_Kp = ky_norm_Kp[peak_idx_Kp] if len(ky_norm_Kp) > 0 else 0
    peak_T_Kp = np.max(T_Kp) if len(T_Kp) > 0 else 0
    plt.plot(ky_norm_Kp, T_Kp, color=color, linewidth=2.5, linestyle='--',
             label=f'N={N} (K\' valley, peak x={peak_ky_norm_Kp:.2f}, T={peak_T_Kp:.3f})')

    # 核心修正5：x轴范围改为归一化后的±1.2（匹配文献）
    plt.xlim(-1.2, 1.2)
    plt.ylim(0, 1.1)  # 略高于1，突出主峰
    plt.xlabel(r'$k_y/k_F$ (normalized)', fontsize=12)  # 归一化x轴标签
    plt.ylabel(r'Transmission $T_N$', fontsize=12)
    plt.title(f'FIG.5: K/K\' Valley Asymmetry (N={N}, R={R}A, E=eps/2)', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.savefig('part4_fig5_N30_only.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved: part4_fig5_N30_only.png")
    print(f"N={N}, R={R}A:")
    print(f"  kF={kF_K:.6f} 1/A")
    print(f"  delta_ky (K)={delta_ky_K:.6f} 1/A")
    print(f"  delta_ky/kF={abs(delta_ky_K)/kF_K:.3f}")
    print(f"  K valley: peak at x={peak_ky_norm_K:.3f}, T_max={peak_T_K:.4f}")
    print(f"  K' valley: peak at x={peak_ky_norm_Kp:.3f}, T_max={peak_T_Kp:.4f}")

# ====================== 主函数======================
if __name__ == "__main__":
    plot_fig5_N30_only()
