#!/usr/bin/env python3
"""
7PZC 受体准备脚本
- 提取 Chain A 的蛋白 + ADP + CRID3
- 计算正确的 box_center
- 生成对接用受体（去掉CRID3，保留ADP）
- 生成 MD 用受体（含ADP，去掉CRID3）

用法: python prepare_7pzc_receptor.py
"""

import os
import subprocess
import numpy as np
from pathlib import Path

RECEPTOR_DIR = Path('/home/dll/NLRP3_2/src/receptor')
ORIGINAL_PDB = RECEPTOR_DIR / '7PZC_original.pdb'

# ─────────────────────────────────────────────
# Step 0: 解析 PDB，理清列格式
# ─────────────────────────────────────────────
def parse_chain_from_line(line):
    """
    7PZC 的 HETATM 行: 残基号是4位(1101),链ID在第22列(index 21)
    标准 PDB: 链ID在列22(index 21), 残基号列23-26(index 22-25)
    但 7PZC HETATM 的残基号占5位(A1101写在22-26位), 链ID仍在21位
    """
    if len(line) < 26:
        return None, None
    chain_id = line[21]          # 标准列22
    try:
        res_seq = int(line[22:26].strip())
    except ValueError:
        res_seq = None
    return chain_id, res_seq

def get_coords(line):
    try:
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        return x, y, z
    except (ValueError, IndexError):
        return None

# ─────────────────────────────────────────────
# Step 1: 分析原始 PDB 的配体分布
# ─────────────────────────────────────────────
print("=" * 60)
print("Step 1: 分析原始 7PZC 配体分布")
print("=" * 60)

chain_ligands = {}  # {chain: {resseq: resname}}
with open(ORIGINAL_PDB) as f:
    for line in f:
        if not line.startswith('HETATM'):
            continue
        resname = line[17:20].strip()
        if resname == 'HOH':
            continue
        chain_id, res_seq = parse_chain_from_line(line)
        if chain_id not in chain_ligands:
            chain_ligands[chain_id] = {}
        if res_seq not in chain_ligands[chain_id]:
            chain_ligands[chain_id][res_seq] = resname

print("\n各链配体情况:")
for chain in sorted(chain_ligands.keys()):
    for resseq, resname in sorted(chain_ligands[chain].items()):
        print(f"  Chain {chain}: 残基{resseq} = {resname}")

# 确定 Chain A 的配体
chain_a_ligands = chain_ligands.get('A', {})
adp_resseq   = None
crid3_resseq = None
for resseq, resname in chain_a_ligands.items():
    if resname == 'ADP':
        adp_resseq = resseq
    elif resname not in ('HOH', 'NA', 'CL', 'MG'):
        crid3_resseq = resseq
        crid3_name   = resname

print(f"\nChain A: ADP残基号={adp_resseq}, CRID3残基号={crid3_resseq}(名={crid3_name})")

# ─────────────────────────────────────────────
# Step 2: 计算 CRID3 和 ADP 质心
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 2: 计算结合位点坐标")
print("=" * 60)

crid3_coords = []
adp_coords   = []

with open(ORIGINAL_PDB) as f:
    for line in f:
        if not line.startswith('HETATM'):
            continue
        chain_id, res_seq = parse_chain_from_line(line)
        if chain_id != 'A':
            continue
        coords = get_coords(line)
        if coords is None:
            continue
        if res_seq == crid3_resseq:
            crid3_coords.append(coords)
        elif res_seq == adp_resseq:
            adp_coords.append(coords)

crid3_center = np.mean(crid3_coords, axis=0)
adp_center   = np.mean(adp_coords, axis=0)

print(f"\nCRID3 质心: x={crid3_center[0]:.2f}, y={crid3_center[1]:.2f}, z={crid3_center[2]:.2f}")
print(f"ADP   质心: x={adp_center[0]:.2f}, y={adp_center[1]:.2f}, z={adp_center[2]:.2f}")

# box_center 用 CRID3 质心（结合口袋中心）
box_center = crid3_center
print(f"\n✅ 推荐 box_center: [{box_center[0]:.1f}, {box_center[1]:.1f}, {box_center[2]:.1f}]")
print(f"   你之前的设置:     [186.0, 203.0, 121.5]")
print(f"   偏差: {np.linalg.norm(box_center - np.array([186.0, 203.0, 121.5])):.1f} Å")

# ─────────────────────────────────────────────
# Step 3: 提取 Chain A（蛋白 + ADP + CRID3）
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 3: 提取 Chain A 完整结构")
print("=" * 60)

out_full = RECEPTOR_DIR / '7PZC_chainA_full.pdb'
n_atom = n_adp = n_crid3 = 0

with open(ORIGINAL_PDB) as f_in, open(out_full, 'w') as f_out:
    for line in f_in:
        record = line[:6].strip()
        
        if record == 'ATOM':
            chain_id = line[21]
            if chain_id == 'A':
                f_out.write(line)
                n_atom += 1
                
        elif record == 'HETATM':
            chain_id, res_seq = parse_chain_from_line(line)
            resname = line[17:20].strip()
            if resname == 'HOH':
                continue
            if chain_id == 'A':
                # 重写行：把残基名写清楚
                f_out.write(line)
                if res_seq == adp_resseq:
                    n_adp += 1
                elif res_seq == crid3_resseq:
                    n_crid3 += 1
                    
        elif record in ('TER', 'END'):
            f_out.write(line)

print(f"  蛋白原子: {n_atom}")
print(f"  ADP 原子: {n_adp}")
print(f"  CRID3 原子: {n_crid3}")
print(f"  输出: {out_full}")

# ─────────────────────────────────────────────
# Step 4: 生成对接用受体（去CRID3，保留ADP）
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 4: 生成对接用受体（去CRID3，保留ADP）")
print("=" * 60)

out_docking = RECEPTOR_DIR / '7PZC_chainA_for_docking.pdb'

with open(ORIGINAL_PDB) as f_in, open(out_docking, 'w') as f_out:
    for line in f_in:
        record = line[:6].strip()
        
        if record == 'ATOM':
            if line[21] == 'A':
                f_out.write(line)
                
        elif record == 'HETATM':
            chain_id, res_seq = parse_chain_from_line(line)
            resname = line[17:20].strip()
            if resname == 'HOH':
                continue
            if chain_id == 'A' and res_seq == adp_resseq:
                # 保留 ADP，维持口袋构象
                f_out.write(line)
            # CRID3 跳过
                
        elif record in ('TER', 'END'):
            f_out.write(line)

print(f"  对接用受体（含ADP无CRID3）: {out_docking}")

# ─────────────────────────────────────────────
# Step 5: 生成 MD 用受体（只有蛋白，去所有配体）
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 5: 生成 MD 用纯蛋白受体")
print("=" * 60)

out_md = RECEPTOR_DIR / '7PZC_chainA_protein_only.pdb'

with open(ORIGINAL_PDB) as f_in, open(out_md, 'w') as f_out:
    for line in f_in:
        record = line[:6].strip()
        if record == 'ATOM' and line[21] == 'A':
            f_out.write(line)
        elif record in ('TER', 'END'):
            f_out.write(line)

print(f"  纯蛋白受体: {out_md}")

# ─────────────────────────────────────────────
# Step 6: 用 obabel 转换 pdbqt（对接用）
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 6: 转换 pdbqt 格式")
print("=" * 60)

out_pdbqt = RECEPTOR_DIR / 'NLRP3_7PZC_chainA_v2.pdbqt'

try:
    result = subprocess.run(
        ['obabel', str(out_docking), '-O', str(out_pdbqt), '-xr'],
        capture_output=True, text=True, timeout=60
    )
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 1000:
        print(f"  ✅ pdbqt 生成成功: {out_pdbqt}")
    else:
        print(f"  ⚠️  obabel 输出: {result.stderr[:300]}")
        print(f"  手动运行: obabel {out_docking} -O {out_pdbqt} -xr")
except FileNotFoundError:
    print("  ⚠️  obabel 未找到，请手动运行:")
    print(f"  conda run -n nlrp3 obabel {out_docking} -O {out_pdbqt} -xr")

# ─────────────────────────────────────────────
# Step 7: 输出配置文件建议
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ 配置文件更新建议")
print("=" * 60)

cx, cy, cz = box_center

print(f"""
# ── 关键修改（复制到 validation_config.yaml）──

receptor_pdbqt: /home/dll/NLRP3_2/src/receptor/NLRP3_7PZC_chainA_v2.pdbqt
receptor_pdb:   /home/dll/NLRP3_2/src/receptor/7PZC_chainA_protein_only.pdb

# 正确的结合口袋坐标（来自CRID3质心）
box_center: [{cx:.1f}, {cy:.1f}, {cz:.1f}]
box_size: [20, 20, 20]          # 从22缩小到20，更聚焦

# 你之前用的坐标 [186.0, 203.0, 121.5] 偏差约 {np.linalg.norm(box_center - np.array([186.0, 203.0, 121.5])):.1f} Å
""")

# ─────────────────────────────────────────────
# Step 8: 检查你之前受体的问题
# ─────────────────────────────────────────────
print("=" * 60)
print("Step 8: 对比旧受体文件")
print("=" * 60)

old_receptor = RECEPTOR_DIR / 'NLRP3_7PZC_chainA.pdb'
if old_receptor.exists():
    with open(old_receptor) as f:
        lines = f.readlines()
    atom_lines = [l for l in lines if l.startswith('ATOM')]
    hetatm_lines = [l for l in lines if l.startswith('HETATM')]
    first_coord = None
    if atom_lines:
        first_coord = get_coords(atom_lines[0])
    
    print(f"  旧文件行数: {len(lines)}")
    print(f"  ATOM 行: {len(atom_lines)}")
    print(f"  HETATM 行: {len(hetatm_lines)} (配体全被删了!)")
    if first_coord:
        print(f"  第一个原子坐标: {first_coord}")
    
    # 计算旧文件蛋白质心
    old_coords = []
    for l in atom_lines[::10]:  # 采样
        c = get_coords(l)
        if c:
            old_coords.append(c)
    if old_coords:
        old_center = np.mean(old_coords, axis=0)
        print(f"  旧文件蛋白质心(采样): {old_center}")
        
    # 计算新文件蛋白质心
    new_coords = []
    with open(out_full) as f:
        for l in f:
            if l.startswith('ATOM'):
                c = get_coords(l)
                if c:
                    new_coords.append(c)
    if new_coords:
        new_center_prot = np.mean(new_coords[::10], axis=0)
        print(f"  新文件蛋白质心(采样): {new_center_prot}")
        print(f"  两者偏差: {np.linalg.norm(np.array(old_center) - new_center_prot):.2f} Å")
else:
    print(f"  旧受体文件不存在: {old_receptor}")

print("\n完成！")