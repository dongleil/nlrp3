import os
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 必须在 import pyplot 之前
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ================= 配置区域 =================
# 1. 数据源目录
BASE_DIR = Path("/home/dll/NLRP3_2/test_results/a2_100ns/md_work/mol_00000")

# 2. 图片保存目标目录 (对应的 Linux 路径)
FIGURE_SEP_DIR = Path("/home/dll/NLRP3_2/test_results/a2_100ns/figures")
# 自动创建目录（如果不存在的话）
FIGURE_SEP_DIR.mkdir(parents=True, exist_ok=True)

# 3. 绝对路径：gmx 执行文件
GMX_BIN = "/home/dll/miniconda3/envs/gmx_cuda/bin/gmx"

# 4. 输入输出文件
TPR_FILE      = BASE_DIR / "md.tpr"
TRAJ_FILE     = BASE_DIR / "md_nopbc.xtc"
NDX_FILE      = BASE_DIR / "index.ndx"
OUTPUT_XVG    = BASE_DIR / "ligand_rmsd_analysis.xvg"
# 修改此处：将图片保存到 figures 目录下，文件名为 mol_00000_rmsd.png
OUTPUT_FIGURE = FIGURE_SEP_DIR / "mol_00000_rmsd.png"

# 选组：如果你的 ndx 里配体组名不是 LIG，请修改
LIG_GROUP = "LIG" 
# ============================================

def run_rmsd_calc():
    print(f"--- 正在调用 GROMACS ---")
    print(f"使用路径: {GMX_BIN}")
    
    if not os.path.exists(GMX_BIN):
        print(f"错误：在该路径下找不到 gmx 执行文件。")
        return False

    # 构建命令
    cmd = [
        GMX_BIN, "rms",
        "-s", str(TPR_FILE),
        "-f", str(TRAJ_FILE),
        "-o", str(OUTPUT_XVG),
        "-n", str(NDX_FILE),
        "-tu", "ns"
    ]
    
    # 交互输入：Backbone 拟合，LIG 计算
    input_str = f"Backbone\n{LIG_GROUP}\n"
    
    try:
        process = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, text=True, cwd=str(BASE_DIR)
        )
        stdout, stderr = process.communicate(input=input_str)
        
        if process.returncode == 0:
            print("RMSD .xvg 文件生成成功。")
            return True
        else:
            print(f"GMX 运行出错：\n{stderr}")
            return False
    except Exception as e:
        print(f"程序执行异常: {e}")
        return False

def parse_and_plot():
    """解析并绘图：Å 单位转换逻辑"""
    times, rmsds_nm = [], []
    if not OUTPUT_XVG.exists():
        print(f"错误：找不到数据文件 {OUTPUT_XVG}")
        return

    with open(OUTPUT_XVG, 'r') as f:
        for line in f:
            if line.startswith(('@', '#')): continue
            parts = line.split()
            if len(parts) >= 2:
                times.append(float(parts[0]))
                rmsds_nm.append(float(parts[1]))

    # 单位转换核心：nm -> Å
    times = np.array(times)
    rmsds_ang = np.array(rmsds_nm) * 10.0
    
    # 统计信息
    stable_mean = np.mean(rmsds_ang[len(rmsds_ang)//2:])
    full_mean = np.mean(rmsds_ang)
    max_val = np.max(rmsds_ang)

    # 绘图设置
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6), dpi=150)
    
    # 绘制 RMSD 曲线
    plt.plot(times, rmsds_ang, color='#0984e3', linewidth=1.5, label='Ligand RMSD')
    
    # 绘制稳定期均值参考线
    plt.axhline(y=stable_mean, color='#d63031', linestyle='--', 
                label=f'Stable Mean (Last 50%): {stable_mean:.2f} Å')

    plt.title(f"Ligand RMSD Analysis - mol_00000", fontsize=15)
    plt.xlabel("Time (ns)", fontsize=12)
    plt.ylabel("RMSD (Å)", fontsize=12)
    plt.ylim(0, max(max_val * 1.2, 5.0))
    
    # 标注计算数值
    stats_text = (f"Max: {max_val:.2f} Å\n"
                  f"Full Mean: {full_mean:.2f} Å\n"
                  f"Stable Mean: {stable_mean:.2f} Å")
    plt.text(0.02, 0.95, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.legend(loc='lower right')
    plt.tight_layout()
    
    # 保存到指定的 figures 目录
    plt.savefig(OUTPUT_FIGURE)
    plt.close() # 释放内存
    
    print(f"--- 分析完成 ---")
    print(f"分析图已保存至: {OUTPUT_FIGURE}")
    print(f"结论：配体在 100ns 后的稳定 RMSD 约为 {stable_mean:.2f} Å")

if __name__ == "__main__":
    if run_rmsd_calc():
        parse_and_plot()