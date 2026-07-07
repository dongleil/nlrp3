#!/usr/bin/env python3
"""
重新分析已有 MD 轨迹（修复 bug 后）
用法: python reanalyze.py <md_work/mol_00000>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src' / 'evaluation'))
# 注意：先用修复后的 validation_修改.py 文件名
from validation_修改 import GMXMDSimulation

if __name__ == '__main__':
    mol_dir = Path(sys.argv[1]).resolve()
    print(f"分析目录: {mol_dir}")

    sim = GMXMDSimulation(
        receptor_pdb='/home/dll/NLRP3_2/src/receptor/NLRP3_7PZC_chainA.pdb',
        work_dir=str(mol_dir.parent),
        gmx_executable='/home/dll/miniconda3/envs/gmx_cuda/bin/gmx',
    )

    # 从 md.gro 读出真实配体残基名
    lig_resname = 'MOL'  # 你的日志显示是 MOL

    result = sim.analyze_trajectory(mol_dir, lig_resname=lig_resname)

    print("\n" + "=" * 60)
    print("修复后的真实分析结果")
    print("=" * 60)
    for k, v in result.items():
        if isinstance(v, list):
            continue
        print(f"  {k:25s} = {v}")