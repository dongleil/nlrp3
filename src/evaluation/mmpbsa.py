import os
import subprocess
import shutil
import matplotlib
matplotlib.use('Agg') # 禁用 GUI
from pathlib import Path

# ================= 配置区域 =================
# 1. 原始数据目录 (100ns 模拟的目录)
BASE_DIR = Path("/home/dll/NLRP3_2/test_results/a1_100ns/md_work/mol_00000")

# 2. 目标保存目录
FIGURE_SEP_DIR = Path("/home/dll/NLRP3_2/test_results/a1_100ns/figures")
FIGURE_SEP_DIR.mkdir(parents=True, exist_ok=True)

# 3. 软件路径
GMX_BIN    = "/home/dll/miniconda3/envs/gmx_cuda/bin/gmx"
MMPBSA_BIN = "/home/dll/miniconda3/envs/nlrp3/bin/gmx_MMPBSA"

# 4. 计算参数
START_FRAME = 5001   # 后 50ns
END_FRAME   = 10001  
INTERVAL    = 50     
LIG_RESNAME = "LIG"  

# 输入文件
TPR_FILE  = BASE_DIR / "md.tpr"
XTC_FILE  = BASE_DIR / "md_nopbc.xtc"
NDX_FILE  = BASE_DIR / "index.ndx"
TOP_FILE  = BASE_DIR / "topol.top"
# ============================================

def create_mmpbsa_in():
    in_file = BASE_DIR / "mmpbsa.in"
    content = f"""&general
sys_name="mol_00000",
startframe={START_FRAME},
endframe={END_FRAME},
interval={INTERVAL},
forcefield="leaprc.protein.ff14SB",
/
&gb
igb=5, saltcon=0.150,
/
"""
    with open(in_file, "w") as f:
        f.write(content)
    return in_file

def run_mmpbsa():
    in_file = create_mmpbsa_in()
    print(f"--- 启动 MM-PBSA 计算 ---")
    
    cmd = [
        MMPBSA_BIN, "-O",
        "-i",  str(in_file),
        "-cs", str(TPR_FILE),
        "-ct", str(XTC_FILE),
        "-ci", str(NDX_FILE),
        "-cg", "Protein", LIG_RESNAME,
        "-cp", str(TOP_FILE),
        "-gmx", GMX_BIN
    ]
    
    try:
        process = subprocess.Popen(cmd, cwd=str(BASE_DIR))
        process.wait()
        return process.returncode == 0
    except Exception as e:
        print(f"运行异常: {e}")
        return False

def move_results_to_figures():
    """将生成的图片和重要数据移动到指定的 figures 目录"""
    print(f"--- 正在整理结果至 {FIGURE_SEP_DIR} ---")
    
    # 需要移动的文件后缀
    target_extensions = ['*.png', '*.pdf', '*.dat', '*.csv', '*.xlsx']
    
    moved_count = 0
    for ext in target_extensions:
        for file_path in BASE_DIR.glob(ext):
            # 排除掉原始输入文件
            if file_path.name in ["mmpbsa.in"]: continue
            
            # 构造新文件名：增加分子前缀
            new_name = f"mol_00000_{file_path.name}"
            dest_path = FIGURE_SEP_DIR / new_name
            
            # 移动文件
            shutil.move(str(file_path), str(dest_path))
            moved_count += 1
            
    print(f"已成功移动 {moved_count} 个结果文件到 figures 目录。")

if __name__ == "__main__":
    required_files = [TPR_FILE, XTC_FILE, NDX_FILE, TOP_FILE]
    missing = [f.name for f in required_files if not f.exists()]
    
    if missing:
        print(f"错误：缺少文件: {missing}")
    else:
        if run_mmpbsa():
            move_results_to_figures()
            print("\n全部流程完成！请在 Windows 下查看：")
            print(f"\\\\wsl.localhost\\Ubuntu\\home\\dll\\NLRP3_2\\test_results\\1ns\\figures")