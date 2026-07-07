import MDAnalysis as mda
import numpy as np
from pathlib import Path

# 指向你刚跑完的 MD 输出目录（根据实际路径修改）
md_dir = Path("test_results/NLRP3_7PZC_MCC950_QuickTest_20260524_210356/md_work/mol_00000")

# 加载初始结构（溶剂化前的 complex.gro）和蛋白参考
complex_gro = md_dir / "complex.gro"
protein_gro = md_dir / "protein.gro"
receptor_pdb = Path("receptor/NLRP3_NACHT.pdb")  # 你的受体文件

u_complex = mda.Universe(str(complex_gro))
u_prot = mda.Universe(str(protein_gro))

lig = u_complex.select_atoms("resname MOL")
prot_ca_complex = u_complex.select_atoms("protein and name CA")
prot_ca_protein = u_prot.select_atoms("protein and name CA")

# 配体质心
lig_com = lig.center_of_mass()

# 蛋白 CA 质心（用 protein.gro 作为参考）
ca_com = prot_ca_protein.center_of_mass()

# 配体到蛋白 CA 质心的距离
dist = np.linalg.norm(lig_com - ca_com)
print(f"配体质心距离蛋白 CA 质心: {dist:.2f} nm ({dist*10:.1f} Å)")

# 配体周围 10 Å 内有多少蛋白重原子
nearby = u_complex.select_atoms(
    f"protein and not name H* and around 10.0 resname MOL"
)
print(f"配体 10 Å 内蛋白重原子数: {len(nearby)}")

if len(nearby) < 20:
    print("❌ 配体不在口袋内！初始结构错误。")
else:
    print("✅ 配体位于结合口袋附近。")