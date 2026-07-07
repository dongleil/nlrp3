#!/usr/bin/env python3
import numpy as np
from Bio.PDB import PDBParser

def double_check(pdb_path, box_center):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('NLRP3', pdb_path)
    box_center = np.array(box_center)

    # --- 维度 1: 关键残基坐标 (Arg351, Ile232, etc.) ---
    res_coords = []
    key_res = [232, 351, 352, 627]
    
    # --- 维度 2: 原配体坐标 (MCC950/CRID3) ---
    # 注意：如果你的 PDB 彻底删除了配体行，这里会搜不到
    # 建议使用刚从 RCSB 下载、未经过任何处理的 7PZC.pdb 运行此脚本
    lig_coords = []

    for model in structure:
        for chain in model:
            for residue in chain:
                # 提取残基 CA 原子
                if residue.id[1] in key_res and 'CA' in residue:
                    res_coords.append(residue['CA'].get_coord())
                
                # 提取配体原子 (HETATM)
                # 7PZC 中的 MCC950 通常标记为 '508' 或 'CRD'
                if residue.id[0].startswith('H_'):
                    for atom in residue:
                        lig_coords.append(atom.get_coord())

    print("="*60)
    print("🛡️  NLRP3 结合位点双重检验报告")
    print("="*60)

    # 结果 1: 残基中心
    if res_coords:
        res_center = np.mean(res_coords, axis=0)
        res_offset = np.linalg.norm(box_center - res_center)
        print(f"1. [残基维度] 中心: {res_center.round(2)}")
        print(f"   偏差: {res_offset:.2f} Å ({'✅ 正常' if res_offset < 5 else '❌ 偏离'})")
    
    # 结果 2: MCC950 质心
    if lig_coords:
        lig_center = np.mean(lig_coords, axis=0)
        lig_offset = np.linalg.norm(box_center - lig_center)
        print(f"\n2. [配体维度] MCC950 质心: {lig_center.round(2)}")
        print(f"   偏差: {lig_offset:.2f} Å ({'✅ 完美重合' if lig_offset < 3 else '⚠️ 有偏移'})")
    else:
        print("\n2. [配体维度] 未在当前 PDB 中检测到 HETATM (MCC950)。")
        print("   💡 建议：下载原始 7PZC.pdb 重新运行此脚本获取绝对参考值。")

    print("-" * 60)
    if lig_coords and res_coords:
        dist_between = np.linalg.norm(res_center - lig_center)
        print(f"💡 交叉验证：残基中心与配体质心间距为 {dist_between:.2f} Å")
        print("   (间距 < 4Å 说明该口袋定位极其稳健)")
    print("="*60)

# 填入你即将使用的新参数
double_check(
    pdb_path="/home/dll/NLRP3_2/src/receptor/7PZC.pdb", 
    box_center=[186.0, 203.0, 121.5],

)