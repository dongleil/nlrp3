# 创建绘图脚本
# !/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np

# 读取RMSD数据
try:
    data = np.loadtxt('rmsd.xvg', comments=['@', '#'])
    time = data[:, 0]  # 时间 (ns)
    rmsd = data[:, 1]  # RMSD (nm)

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 6))

    # 绘制RMSD曲线
    ax.plot(time, rmsd, 'b-', linewidth=1.5, label='Backbone RMSD')

    # 添加平均线
    avg_rmsd = np.mean(rmsd)
    ax.axhline(y=avg_rmsd, color='r', linestyle='--', linewidth=1,
               label=f'Average: {avg_rmsd:.3f} nm')

    # 添加标准差范围
    std_rmsd = np.std(rmsd)
    ax.fill_between(time, avg_rmsd - std_rmsd, avg_rmsd + std_rmsd,
                    alpha=0.2, color='r', label=f'±1σ: {std_rmsd:.3f} nm')

    # 设置标签和标题
    ax.set_xlabel('Time (ns)', fontsize=12)
    ax.set_ylabel('RMSD (nm)', fontsize=12)
    ax.set_title('Protein Backbone RMSD over 100 ns MD Simulation', fontsize=14)

    # 添加网格和图例
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

    # 设置坐标轴范围
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)

    # 保存图片
    plt.tight_layout()
    plt.savefig('rmsd_plot.png', dpi=300, bbox_inches='tight')
    plt.savefig('rmsd_plot.pdf', bbox_inches='tight')

    print("✅ RMSD图已保存为:")
    print("   - rmsd_plot.png (PNG格式)")
    print("   - rmsd_plot.pdf (PDF格式)")
    print(f"\n📊 统计信息:")
    print(f"   平均RMSD: {avg_rmsd:.3f} nm")
    print(f"   标准差:   {std_rmsd:.3f} nm")
    print(f"   最大RMSD: {np.max(rmsd):.3f} nm")
    print(f"   最小RMSD: {np.min(rmsd):.3f} nm")

except Exception as e:
    print(f"❌ 错误: {e}")
    print("请确保已安装 matplotlib: pip install matplotlib")


