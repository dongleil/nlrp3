import numpy as np
from pathlib import Path
import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis as HBA

MOL_DIR     = Path("/home/wyx/nlrp3_project/test_results/NLRP3_7PZC_Test_20260322_015106/md_work/mol_00000")
GRO         = MOL_DIR / "md.gro"
TRAJ        = MOL_DIR / "md.xtc"
LIG_RESNAME = "MOL"

print("加载轨迹...")
u = mda.Universe(str(GRO), str(TRAJ))
print(f"总帧数: {len(u.trajectory)}, 原子数: {len(u.atoms)}")

# 只统计蛋白 ↔ 配体之间的氢键（between 限定两组，排除组内）
hbonds = HBA(
    universe           = u,
    donors_sel         = "name N* O* F*",
    hydrogens_sel      = "name H*",
    acceptors_sel      = "name N* O* F*",
    between            = [["protein", f"resname {LIG_RESNAME}"]],
    d_a_cutoff         = 3.5,
    d_h_a_angle_cutoff = 120,
    update_selections  = False,
)

print("开始氢键分析（只统计蛋白-配体）...")
hbonds.run(verbose=True)

counts = hbonds.count_by_time()
print(f"\n=== 结果 ===")
print(f"氢键均值:   {np.mean(counts):.3f}")
print(f"氢键标准差: {np.std(counts):.3f}")
print(f"氢键最大值: {int(np.max(counts))}")
print(f"非零帧占比: {(counts > 0).sum() / len(counts) * 100:.1f}%")

# 打印出现频率最高的具体氢键（哪些残基参与）
print(f"\n=== 高频氢键（出现>10%帧）===")
try:
    hb_table = hbonds.count_by_type()
    for row in hb_table:
        freq = float(row[4])
        if freq > 0.1:
            print(f"  供体: {row[1]}  受体: {row[3]}  频率: {freq:.3f}")
except Exception as e:
    print(f"  (详细统计跳过: {e})")

out = MOL_DIR / "hbond_mda.csv"
np.savetxt(out, np.column_stack([np.arange(len(counts)), counts]),
           delimiter=",", header="frame,hbond_count", comments="")
print(f"\n逐帧数据已保存: {out}")

# ── 修复高频统计 + 画图 ──────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

counts = np.loadtxt(
    "/home/wyx/nlrp3_project/test_results/NLRP3_7PZC_Test_20260322_015106/md_work/mol_00000/hbond_mda.csv",
    delimiter=",", skiprows=1)
frames, hb = counts[:, 0], counts[:, 1]
time_ns = frames * 0.05   # 每帧 50 ps → ns

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(time_ns, hb, lw=0.5, color='steelblue', alpha=0.7)
ax.axhline(np.mean(hb), color='red', lw=1.2, linestyle='--',
           label=f'均值 {np.mean(hb):.3f}')
ax.set_xlabel('Time (ns)')
ax.set_ylabel('H-bonds')
ax.set_title('Protein–Ligand Hydrogen Bonds (MDAnalysis)')
ax.legend()
plt.tight_layout()
out_fig = "/home/wyx/nlrp3_project/test_results/NLRP3_7PZC_Test_20260322_015106/md_work/mol_00000/hbond_timeseries.png"
plt.savefig(out_fig, dpi=150)
print(f"图已保存: {out_fig}")

# ── 修复高频统计 + 画图 ──────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

counts = np.loadtxt(
    "/home/wyx/nlrp3_project/test_results/NLRP3_7PZC_Test_20260322_015106/md_work/mol_00000/hbond_mda.csv",
    delimiter=",", skiprows=1)
frames, hb = counts[:, 0], counts[:, 1]
time_ns = frames * 0.05   # 每帧 50 ps → ns

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(time_ns, hb, lw=0.5, color='steelblue', alpha=0.7)
ax.axhline(np.mean(hb), color='red', lw=1.2, linestyle='--',
           label=f'均值 {np.mean(hb):.3f}')
ax.set_xlabel('Time (ns)')
ax.set_ylabel('H-bonds')
ax.set_title('Protein–Ligand Hydrogen Bonds (MDAnalysis)')
ax.legend()
plt.tight_layout()
out_fig = "/home/wyx/nlrp3_project/test_results/NLRP3_7PZC_Test_20260322_015106/md_work/mol_00000/hbond_timeseries.png"
plt.savefig(out_fig, dpi=150)
print(f"图已保存: {out_fig}")
