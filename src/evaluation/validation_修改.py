#!/usr/bin/env python3
"""
validation_pipeline_v5.py
================================
多层次计算验证完整管线 (v5 — 全面修复版)

修复记录 (v5, 基于 v4-fixed):
  ★ [FIX-v5-1]  Pocket 组定义: 用 MDAnalysis 替代 gmx select,
                 彻底解决 GROMACS 2025 "Too few selections" 兼容性问题。
  ★ [FIX-v5-2]  gmx select 仅作为 MDAnalysis 不可用时的后备;
                 后备时改用两步法(先选择再重命名), 避免命名语法失败。
  ★ [FIX-v5-3]  center_protein: 读取 YAML 配置, 在 pdb2gmx 前
                 用 editconf 将蛋白居中到原点附近, 避免大坐标下精度问题。
  ★ [FIX-v5-4]  Pocket 定义的距离阈值从 0.8 nm 放宽到 1.0 nm (10 Å),
                 确保捕获完整的结合口袋残基壳层。
  ★ [FIX-v5-5]  COM Distance 在 Pocket 失败时, 用 MDAnalysis 直接计算
                 配体质心 ↔ 口袋残基质心, 不再依赖 gmx distance 的组定义。
  ★ [FIX-v5-6]  analyze_trajectory 末尾添加 MDAnalysis 直接验证路径:
                 当所有 GROMACS 工具分析失败时, 完全用 MDAnalysis 计算
                 配体 RMSD、COM 距离、氢键, 保证至少有分析结果。
  ★ [FIX-v5-7]  配体 RMSD 计算增加对 Pocket 原子数的校验 (≥20),
                 防止口袋定义过少时拟合不稳定。

  保留 v4-fixed 所有修复:
  ★ [FIX-1~8]  同 v4-fixed

流程：
  Stage 1 : ADMET 预筛          (RDKit)
  Stage 2 : AutoDock Vina 对接  (vina python bindings)
  Stage 3 : GROMACS MD 模拟
  Stage 4 : 综合评分排名

用法：
  python validation_pipeline_v5.py --config validation_config.yaml
"""

# ============================================================
# 标准库
# ============================================================
import os
import sys
import time
import json
import math
import shutil
import logging
import argparse
import warnings
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================
# 第三方库
# ============================================================
import yaml
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import QED
from rdkit.Chem import DataStructs
from rdkit.Chem import Draw
from rdkit.Chem import rdMolAlign
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
warnings.filterwarnings('ignore')

import re

# ============================================================
# 日志
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
log = logging.getLogger(__name__)


# ============================================================================
# Part 1: ADMET 评估模块
# ============================================================================

class ADMETCalculator:
    """多来源 ADMET 评估"""

    _pains_params = FilterCatalogParams()
    _pains_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    _pains_catalog = FilterCatalog(_pains_params)

    _herg_risk_smarts = [
        '[NH]c1ccc(cc1)C(=O)',
        'c1ccc(cc1)CCN',
        'c1ccc2[nH]ccc2c1',
    ]
    _herg_risk_patterns = [Chem.MolFromSmarts(s) for s in _herg_risk_smarts
                           if Chem.MolFromSmarts(s) is not None]

    def __init__(self, swissadme_enabled: bool = True,
                 admetlab_key: Optional[str] = None,
                 timeout: int = 30):
        self.swissadme_enabled = swissadme_enabled
        self.admetlab_key      = admetlab_key
        self.timeout           = timeout

    def calculate_rdkit(self, smiles: str) -> Dict:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {'valid': False}

        mw   = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd  = rdMolDescriptors.CalcNumHBD(mol)
        hba  = rdMolDescriptors.CalcNumHBA(mol)
        tpsa = Descriptors.TPSA(mol)
        rot  = rdMolDescriptors.CalcNumRotatableBonds(mol)
        arom = rdMolDescriptors.CalcNumAromaticRings(mol)
        ha   = mol.GetNumHeavyAtoms()
        rings= rdMolDescriptors.CalcNumRings(mol)
        qed  = QED.qed(mol)

        ro5_violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
        veber_pass = (tpsa <= 140 and rot <= 10)
        egan_pass  = (tpsa <= 131.6 and logp <= 5.88)
        bbb_risk   = (tpsa < 60 and logp > 3)
        pains_hit  = self._pains_catalog.HasMatch(mol)
        herg_structural_risk = any(mol.HasSubstructMatch(p)
                                   for p in self._herg_risk_patterns)
        fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)

        try:
            from rdkit.Contrib.SA_Score import sascorer
            sa_score = sascorer.calculateScore(mol)
        except Exception:
            sa_score = None

        return {
            'valid':        True,
            'MW':           round(mw, 2),
            'LogP':         round(logp, 3),
            'HBD':          hbd,
            'HBA':          hba,
            'TPSA':         round(tpsa, 2),
            'RotBonds':     rot,
            'AromaticRings':arom,
            'HeavyAtoms':   ha,
            'Rings':        rings,
            'QED':          round(qed, 4),
            'Fsp3':         round(fsp3, 3),
            'SA_Score':     round(sa_score, 3) if sa_score else None,
            'Ro5_violations': ro5_violations,
            'Ro5_pass':     ro5_violations <= 1,
            'Veber_pass':   veber_pass,
            'Egan_pass':    egan_pass,
            'BBB_risk':     bbb_risk,
            'PAINS':        pains_hit,
            'hERG_structural_risk': herg_structural_risk,
        }

    def score_admet_rdkit(self, props: Dict) -> float:
        if not props.get('valid', False):
            return 0.0
        score = 0.0
        score += props.get('QED', 0) * 0.30
        violations = props.get('Ro5_violations', 4)
        score += max(0, (1 - violations / 2)) * 0.20
        tpsa = props.get('TPSA', 200)
        if 60 <= tpsa <= 120:
            score += 0.15
        elif 40 <= tpsa <= 140:
            score += 0.08
        logp = props.get('LogP', 10)
        if 1.5 <= logp <= 4.5:
            score += 0.15
        elif 0 <= logp <= 5.5:
            score += 0.07
        fsp3 = props.get('Fsp3', 0)
        score += min(fsp3 / 0.5, 1.0) * 0.10
        if props.get('PAINS', False):
            score -= 0.30
        if props.get('hERG_structural_risk', False):
            score -= 0.15
        if props.get('BBB_risk', False):
            score -= 0.05
        return max(0.0, min(1.0, score))

    def query_swissadme(self, smiles: str) -> Dict:
        if not self.swissadme_enabled:
            return {}
        try:
            resp = requests.post(
                'http://www.swissadme.ch/include/smiles_api.php',
                data={'smiles': smiles}, timeout=self.timeout)
            if resp.status_code != 200:
                return {'swissadme_error': f'HTTP {resp.status_code}'}
            data = resp.json()
            if not data or not isinstance(data, list):
                return {'swissadme_error': 'empty_response'}
            mol_data = data[0] if data else {}
            return {
                'swissadme_gi_absorption':    mol_data.get('GI absorption', 'Unknown'),
                'swissadme_bbb_permeant':     mol_data.get('BBB permeant', 'Unknown'),
                'swissadme_pgp_substrate':    mol_data.get('P-gp substrate', 'Unknown'),
                'swissadme_cyp1a2_inhibitor': mol_data.get('CYP1A2 inhibitor', 'Unknown'),
                'swissadme_bioavailability':  mol_data.get('Bioavailability Score', None),
            }
        except Exception as e:
            return {'swissadme_error': str(e)}

    def query_admetlab(self, smiles: str) -> Dict:
        if not self.admetlab_key:
            return {}
        try:
            headers = {'Content-Type': 'application/json',
                       'Authorization': f'Bearer {self.admetlab_key}'}
            payload = {'smiles': [smiles]}
            resp = requests.post(
                'https://admetmesh.scbdd.com/api/v2/predict',
                json=payload, headers=headers, timeout=self.timeout)
            if resp.status_code != 200:
                return {'admetlab_error': f'HTTP {resp.status_code}'}
            data = resp.json()
            results = data.get('results', [{}])[0] if data.get('results') else {}
            return {
                'admetlab_hia':           results.get('HIA_Hou', None),
                'admetlab_caco2':         results.get('Caco-2', None),
                'admetlab_herg_ic50':     results.get('hERG', None),
                'admetlab_ames':          results.get('AMES', None),
            }
        except Exception as e:
            return {'admetlab_error': str(e)}

    def evaluate_batch(self, smiles_list: List[str],
                       use_api: bool = False, n_workers: int = 4) -> pd.DataFrame:
        log.info(f"ADMET 评估: {len(smiles_list):,} 个分子 (API={use_api})")
        results = []
        for smi in tqdm(smiles_list, desc="ADMET 本地计算"):
            row = {'smiles': smi}
            rdkit_props = self.calculate_rdkit(smi)
            row.update(rdkit_props)
            row['admet_score'] = self.score_admet_rdkit(rdkit_props)
            results.append(row)
        df = pd.DataFrame(results)

        if use_api:
            log.info("  调用 SwissADME API...")
            api_results = {}
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(self.query_swissadme, smi): smi
                           for smi in smiles_list}
                for fut in tqdm(as_completed(futures), total=len(futures),
                                desc="SwissADME"):
                    smi = futures[fut]
                    api_results[smi] = fut.result()
            api_df = pd.DataFrame([
                {'smiles': smi, **api_results.get(smi, {})}
                for smi in smiles_list])
            df = df.merge(api_df, on='smiles', how='left')

        log.info(f"  ADMET 评估完成: 有效={df['valid'].sum()}, "
                 f"PAINS命中={df.get('PAINS', pd.Series([False]*len(df))).sum()}")
        return df

    def filter_hard(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        mask = (
            df['valid'].fillna(False) &
            (df['Ro5_violations'].fillna(4) <= 1) &
            (df['TPSA'].fillna(200) <= 140) &
            (df['QED'].fillna(0) >= 0.25) &
            (~df['PAINS'].fillna(True))
        )
        result = df[mask].copy()
        log.info(f"  ADMET 硬截断: {before} → {len(result)} "
                 f"({before - len(result)} 过滤)")
        return result.reset_index(drop=True)


# ============================================================================
# Part 2: AutoDock Vina 对接模块
# ============================================================================

class VinaDocking:
    """AutoDock Vina 分子对接"""

    def __init__(self,
                 receptor_pdbqt:  str,
                 box_center:      Tuple[float, float, float],
                 box_size:        Tuple[float, float, float],
                 receptor_pdb:    Optional[str] = None,
                 vina_executable: str   = 'vina',
                 exhaustiveness:  int   = 16,
                 num_modes:       int   = 9,
                 energy_range:    float = 3.0,
                 cpu:             int   = 4,
                 work_dir:        str   = 'docking_work'):

        self.receptor_pdbqt  = Path(receptor_pdbqt)
        self.box_center      = box_center
        self.box_size        = box_size
        self.receptor_pdb_path = Path(receptor_pdb) if receptor_pdb else None
        self.vina_exec       = vina_executable
        self.exhaustiveness  = exhaustiveness
        self.num_modes       = num_modes
        self.energy_range    = energy_range
        self.cpu             = cpu
        self.work_dir        = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        if not self.receptor_pdbqt.exists():
            raise FileNotFoundError(f"受体文件不存在: {self.receptor_pdbqt}")

        self._vina_mode = self._detect_vina_mode()

    def _detect_vina_mode(self) -> str:
        try:
            from vina import Vina
            log.info("  Vina 模式: Python bindings")
            return 'python'
        except ImportError:
            pass
        try:
            result = subprocess.run([self.vina_exec, '--version'],
                                    capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                log.info(f"  Vina 模式: 命令行 ({self.vina_exec})")
                return 'cli'
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        log.warning("  ⚠️  未找到 Vina，对接步骤将跳过（返回 NaN）")
        return 'unavailable'

    def _smiles_to_pdbqt(self, smiles: str, mol_id: str) -> Optional[Path]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        try:
            mol = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            if AllChem.EmbedMolecule(mol, params) == -1:
                AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        except Exception as e:
            log.debug(f"  3D 构象生成失败 ({mol_id}): {e}")
            return None

        pdbqt_path = self.work_dir / f"{mol_id}.pdbqt"

        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy
            preparator = MoleculePreparation()
            mol_setups = preparator.prepare(mol)
            if mol_setups:
                result = PDBQTWriterLegacy.write_string(mol_setups[0])
                pdbqt_str = result[0] if isinstance(result, tuple) else result
                if pdbqt_str and len(pdbqt_str) > 10:
                    pdbqt_path.write_text(pdbqt_str)
                    return pdbqt_path
        except ImportError:
            pass
        except Exception:
            pass

        try:
            from meeko import MoleculePreparation
            preparator = MoleculePreparation()
            preparator.prepare(mol)
            pdbqt_str = preparator.write_pdbqt_string()
            if pdbqt_str and len(pdbqt_str) > 10:
                pdbqt_path.write_text(pdbqt_str)
                return pdbqt_path
        except Exception:
            pass

        try:
            sdf_path = self.work_dir / f"{mol_id}.sdf"
            mol_noH  = Chem.RemoveHs(mol)
            writer   = Chem.SDWriter(str(sdf_path))
            writer.write(mol_noH)
            writer.close()
            result = subprocess.run(
                ['obabel', str(sdf_path), '-O', str(pdbqt_path), '--gen3d', '-h'],
                capture_output=True, text=True, timeout=30)
            if pdbqt_path.exists() and pdbqt_path.stat().st_size > 10:
                return pdbqt_path
        except Exception:
            pass

        log.warning(f"  所有 PDBQT 转换方法均失败 ({mol_id})")
        return None

    def _dock_one_python(self, ligand_pdbqt: Path, out_pdbqt: Path) -> Optional[float]:
        try:
            from vina import Vina
            v = Vina(sf_name='vina', cpu=self.cpu, verbosity=0)
            v.set_receptor(str(self.receptor_pdbqt))
            v.set_ligand_from_file(str(ligand_pdbqt))
            v.compute_vina_maps(center=list(self.box_center),
                                box_size=list(self.box_size))
            v.dock(exhaustiveness=self.exhaustiveness, n_poses=self.num_modes)
            v.write_poses(str(out_pdbqt), n_poses=1, overwrite=True)
            energies = v.energies(n_poses=1)
            return float(energies[0][0])
        except Exception as e:
            log.debug(f"  Vina Python 对接失败: {e}")
            return None

    def _dock_one_cli(self, ligand_pdbqt: Path, out_pdbqt: Path) -> Optional[float]:
        cmd = [
            self.vina_exec,
            '--receptor',       str(self.receptor_pdbqt),
            '--ligand',         str(ligand_pdbqt),
            '--out',            str(out_pdbqt),
            '--center_x',       str(self.box_center[0]),
            '--center_y',       str(self.box_center[1]),
            '--center_z',       str(self.box_center[2]),
            '--size_x',         str(self.box_size[0]),
            '--size_y',         str(self.box_size[1]),
            '--size_z',         str(self.box_size[2]),
            '--exhaustiveness', str(self.exhaustiveness),
            '--num_modes',      str(self.num_modes),
            '--energy_range',   str(self.energy_range),
            '--cpu',            str(self.cpu),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            for line in result.stdout.split('\n'):
                if line.strip().startswith('1 '):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1])
            if out_pdbqt.exists():
                for line in out_pdbqt.read_text().split('\n'):
                    if 'REMARK VINA RESULT' in line:
                        return float(line.split()[3])
            return None
        except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
            log.debug(f"  Vina CLI 对接失败: {e}")
            return None

    def dock_batch(self, df: pd.DataFrame, smiles_col: str = 'smiles',
                   binding_cutoff: float = -8.5,
                   output_complex_pdb: bool = True) -> pd.DataFrame:
        if self._vina_mode == 'unavailable':
            df = df.copy()
            df['vina_score'] = np.nan
            df['vina_pose_pdbqt'] = None
            if output_complex_pdb:
                df['vina_complex_pdb'] = None
            return df

        log.info(f"\n[Docking] AutoDock Vina 批量对接: {len(df):,} 个分子")
        log.info(f"  结合能截断: {binding_cutoff} kcal/mol")
        log.info(f"  exhaustiveness={self.exhaustiveness}, modes={self.num_modes}")

        scores, poses, complex_pdbs = [], [], []
        t0 = time.time()

        for i, row in tqdm(df.iterrows(), total=len(df), desc="Vina 对接"):
            smi    = row[smiles_col]
            mol_id = f"mol_{i:05d}"
            lig_pdbqt = self._smiles_to_pdbqt(smi, mol_id)
            if lig_pdbqt is None:
                scores.append(np.nan); poses.append(None); complex_pdbs.append(None)
                continue

            out_pdbqt = self.work_dir / f"{mol_id}_out.pdbqt"
            if self._vina_mode == 'python':
                energy = self._dock_one_python(lig_pdbqt, out_pdbqt)
            else:
                energy = self._dock_one_cli(lig_pdbqt, out_pdbqt)

            if energy is not None and out_pdbqt.exists():
                scores.append(energy)
                poses.append(str(out_pdbqt))
                if output_complex_pdb:
                    output_files = self._pdbqt_to_complex_pdb(out_pdbqt, smiles=smi)
                    if output_files:
                        complex_file = (output_files.get('mol2') or
                                        output_files.get('pdb_with_bonds') or
                                        output_files.get('pdb'))
                        complex_pdbs.append(str(complex_file) if complex_file else None)
                    else:
                        complex_pdbs.append(None)
                else:
                    complex_pdbs.append(None)
            else:
                scores.append(np.nan); poses.append(None); complex_pdbs.append(None)

        elapsed = time.time() - t0
        df = df.copy()
        df['vina_score'] = scores
        df['vina_pose_pdbqt'] = poses
        if output_complex_pdb:
            df['vina_complex_pdb'] = complex_pdbs

        valid_scores = df['vina_score'].dropna()
        log.info(f"  对接完成: {len(valid_scores)}/{len(df)} 成功, 耗时 {elapsed:.1f}s")
        if len(valid_scores) > 0:
            log.info(f"  分值范围: {valid_scores.min():.2f} ~ {valid_scores.max():.2f} kcal/mol")
            n_pass = (valid_scores <= binding_cutoff).sum()
            log.info(f"  通过截断 ({binding_cutoff}): {n_pass}/{len(valid_scores)}")
        if output_complex_pdb:
            n_complex = df['vina_complex_pdb'].notna().sum()
            log.info(f"  复合物 PDB 生成: {n_complex}/{len(df)} 成功")
        return df

    def _pdbqt_to_complex_pdb(self, ligand_pdbqt: Path, smiles: str = None,
                               receptor_pdb: str = None) -> Dict[str, Path]:
        if receptor_pdb is None:
            if self.receptor_pdb_path and self.receptor_pdb_path.exists():
                receptor_pdb = self.receptor_pdb_path
            else:
                receptor_pdb = self.receptor_pdbqt.with_suffix('.pdb')

        receptor_pdb = Path(receptor_pdb)
        if not receptor_pdb.exists():
            log.warning(f"  受体 PDB 不存在: {receptor_pdb}，无法生成复合物 PDB")
            return {}

        out_pdb = ligand_pdbqt.with_suffix('.complex.pdb')
        try:
            result = subprocess.run(
                ['obabel', '-ipdbqt', str(ligand_pdbqt), '-opdb', '-O', str(out_pdb)],
                capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and out_pdb.exists():
                return self._merge_receptor_ligand_pdb(receptor_pdb, out_pdb, smiles=smiles)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        try:
            return self._manual_pdbqt_to_pdb(ligand_pdbqt, receptor_pdb, out_pdb, smiles=smiles)
        except Exception:
            pass
        return {}

    def _smiles_to_pdb_with_bonds(self, smiles: str, ref_pdb: Path) -> Optional[Path]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mol, params) == -1:
            AllChem.EmbedMolecule(mol, useRandomCoords=True)
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        except Exception:
            pass
        ref_mol = Chem.MolFromPDBFile(str(ref_pdb), removeHs=False)
        if ref_mol is None:
            ref_mol = Chem.MolFromPDBFile(str(ref_pdb), removeHs=True)
        if ref_mol is not None:
            try:
                mol_noH = Chem.RemoveHs(mol)
                ref_noH = Chem.RemoveHs(ref_mol)
                rdMolAlign.AlignMol(mol_noH, ref_noH)
            except Exception:
                pass
        out_pdb = ref_pdb.parent / f"{ref_pdb.stem}_with_bonds.pdb"
        try:
            Chem.MolToPDBFile(mol, str(out_pdb))
            return out_pdb
        except Exception:
            return None

    def _merge_receptor_ligand_pdb(self, receptor_pdb: Path, ligand_pdb: Path,
                                    smiles: str = None) -> Dict[str, Path]:
        output_files = {}
        if not receptor_pdb.exists():
            return output_files
        rec_lines = receptor_pdb.read_text().splitlines()
        base_name = ligand_pdb.stem.replace('.complex', '').replace('_out', '').replace('_ligand', '')
        complex_pdb = ligand_pdb.parent / f"{base_name}_complex.pdb"
        with open(complex_pdb, 'w') as out_f:
            for line in rec_lines:
                if line.startswith(('ATOM', 'HETATM', 'TER')):
                    out_f.write(line + '\n')
            lig_lines = ligand_pdb.read_text().splitlines()
            for line in lig_lines:
                if line.startswith(('ATOM', 'HETATM')):
                    out_f.write(line + '\n')
            out_f.write('END\n')
        output_files['pdb'] = complex_pdb

        if smiles:
            lig_with_bonds = self._smiles_to_pdb_with_bonds(smiles, ligand_pdb)
            if lig_with_bonds and lig_with_bonds.exists():
                complex_with_bonds = ligand_pdb.parent / f"{base_name}_complex_with_bonds.pdb"
                with open(complex_with_bonds, 'w') as out_f:
                    for line in rec_lines:
                        if line.startswith(('ATOM', 'HETATM', 'TER')):
                            out_f.write(line + '\n')
                    lig_bond_lines = lig_with_bonds.read_text().splitlines()
                    for line in lig_bond_lines:
                        if line.startswith(('ATOM', 'HETATM', 'CONECT')):
                            out_f.write(line + '\n')
                    out_f.write('END\n')
                output_files['pdb_with_bonds'] = complex_with_bonds
        return output_files

    def _manual_pdbqt_to_pdb(self, pdbqt_path: Path, receptor_pdb: Path,
                              out_pdb: Path, smiles: str = None) -> Dict[str, Path]:
        pdb_lines = []
        for line in pdbqt_path.read_text().splitlines():
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                continue
            try:
                atom_serial = line[6:11].strip()
                atom_name   = line[12:16].strip()
                res_name    = line[17:20].strip()
                chain       = line[21] if len(line) > 21 else ' '
                res_seq     = line[22:26].strip()
                x, y, z     = line[30:38].strip(), line[38:46].strip(), line[46:54].strip()
                occupancy   = line[54:60].strip() if len(line) > 54 else '1.00'
                temp_factor = line[60:66].strip() if len(line) > 60 else '0.00'
                element     = line[77:79].strip() if len(line) > 77 else atom_name[0]
                pdb_line = (
                    f"ATOM  {int(atom_serial):5d} {atom_name:4s} {res_name:3s} "
                    f"{chain}{int(res_seq):4d}    "
                    f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}"
                    f"{float(occupancy):6.2f}{float(temp_factor):6.2f}          "
                    f"{element:2s}  \n")
                pdb_lines.append(pdb_line)
            except (ValueError, IndexError):
                continue
        if pdb_lines:
            temp_lig_pdb = pdbqt_path.with_suffix('.lig.pdb')
            with open(temp_lig_pdb, 'w') as f:
                for line in pdb_lines:
                    f.write(line)
                f.write('TER\n')
            return self._merge_receptor_ligand_pdb(receptor_pdb, temp_lig_pdb, smiles=smiles)
        return {}

    def filter_by_binding(self, df: pd.DataFrame, cutoff: float = -8.5) -> pd.DataFrame:
        before = len(df)
        mask = df['vina_score'].notna() & (df['vina_score'] <= cutoff)
        result = df[mask].copy().sort_values('vina_score').reset_index(drop=True)
        log.info(f"  Vina 过滤: {before} → {len(result)} (截断={cutoff} kcal/mol)")
        return result


# ============================================================================
# Part 3: GNINA 交叉验证对接（可选）
# ============================================================================

class GNINADocking:
    """GNINA 深度学习对接"""

    def __init__(self, receptor_pdb, box_center, box_size,
                 gnina_executable='gnina', cnn_scoring='rescore',
                 work_dir='gnina_work'):
        self.receptor_pdb = Path(receptor_pdb)
        self.box_center   = box_center
        self.box_size     = box_size
        self.gnina_exec   = gnina_executable
        self.cnn_scoring  = cnn_scoring
        self.work_dir     = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._available   = self._check_gnina()

    def _check_gnina(self) -> bool:
        try:
            r = subprocess.run([self.gnina_exec, '--version'],
                               capture_output=True, timeout=5)
            return r.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            log.warning("  GNINA 不可用，跳过交叉验证对接")
            return False

    def rescore_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._available:
            df = df.copy()
            df['gnina_cnn_score'] = np.nan
            df['gnina_affinity']  = np.nan
            return df

        log.info(f"\n[GNINA] 交叉验证对接: {len(df):,} 个分子")
        cnn_scores, affinities = [], []
        for i, row in tqdm(df.iterrows(), total=len(df), desc="GNINA"):
            pose_file = row.get('vina_pose_pdbqt')
            if not pose_file or not Path(pose_file).exists():
                cnn_scores.append(np.nan); affinities.append(np.nan)
                continue
            out_file = self.work_dir / f"gnina_{i:05d}_out.pdbqt"
            cmd = [
                self.gnina_exec,
                '--receptor', str(self.receptor_pdb), '--ligand', str(pose_file),
                '--out', str(out_file),
                '--center_x', str(self.box_center[0]),
                '--center_y', str(self.box_center[1]),
                '--center_z', str(self.box_center[2]),
                '--size_x', str(self.box_size[0]),
                '--size_y', str(self.box_size[1]),
                '--size_z', str(self.box_size[2]),
                '--cnn_scoring', self.cnn_scoring, '--num_modes', '1', '--no_gpu',
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                cnn_s, aff = self._parse_gnina_output(result.stdout)
                cnn_scores.append(cnn_s); affinities.append(aff)
            except Exception:
                cnn_scores.append(np.nan); affinities.append(np.nan)

        df = df.copy()
        df['gnina_cnn_score'] = cnn_scores
        df['gnina_affinity']  = affinities
        return df

    @staticmethod
    def _parse_gnina_output(stdout):
        cnn_s, aff = None, None
        for line in stdout.split('\n'):
            if 'CNNscore' in line:
                try: cnn_s = float(line.split()[-1])
                except ValueError: pass
            if 'Affinity:' in line:
                try: aff = float(line.split()[1])
                except (ValueError, IndexError): pass
        return cnn_s, aff


# ============================================================================
# Part 3b: MM-PBSA
# ============================================================================

class MMPBSACalculator:
    """基于现有 MD 轨迹计算 MM-PBSA 结合自由能"""

    def __init__(self, gmx_executable='gmx', mmpbsa_executable='gmx_MMPBSA',
                 startframe=1, endframe=1000, interval=10,
                 pb_istrng=0.15, n_threads=8):
        self.gmx        = gmx_executable
        self.mmpbsa     = mmpbsa_executable
        self.startframe = startframe
        self.endframe   = endframe
        self.interval   = interval
        self.n_threads  = n_threads
        self.pb_istrng  = pb_istrng
        self._available = self._check()

    def _check(self) -> bool:
        try:
            r = subprocess.run([self.mmpbsa, '--version'],
                               capture_output=True, timeout=10)
            if r.returncode == 0:
                log.info(f"  gmx_MMPBSA 可用: {self.mmpbsa}")
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        log.warning("  ⚠️  gmx_MMPBSA 不可用，跳过自由能计算")
        return False

    @staticmethod
    def _get_ndx_group_index(ndx, group_name):
        if not ndx.exists():
            return None
        groups = re.findall(r'\[\s*(.+?)\s*\]', ndx.read_text())
        for i, g in enumerate(groups):
            if g.strip() == group_name:
                return i
        return None

    def _detect_endframe(self, xtc, mol_dir):
        try:
            r = subprocess.run(
                [self.gmx, 'check', '-f', str(xtc)],
                capture_output=True, text=True, timeout=120, cwd=str(mol_dir))
            for line in (r.stdout + r.stderr).split('\n'):
                m = re.search(r'Last frame\s+(\d+)', line)
                if m:
                    actual = int(m.group(1))
                    if actual < self.endframe:
                        log.info(f"  MM-PBSA: 轨迹实际帧数={actual}，"
                                 f"调整 endframe {self.endframe}→{actual}")
                    return min(actual, self.endframe)
        except Exception:
            pass
        return self.endframe

    def _write_input(self, path, endframe):
        path.write_text(
            f"&general\n"
            f"  startframe={self.startframe}, endframe={endframe}, interval={self.interval},\n"
            f"  verbose=2, keep_files=0,\n/\n"
            f"&gb\n  igb=5,\n  saltcon=0.15,\n/\n")

    def _parse_results(self, dat):
        if not dat.exists():
            return {'mmpbsa_dg': np.nan, 'mmpbsa_error': 'output_missing'}
        content = dat.read_text()
        result = {}
        m = re.search(r'ΔTOTAL\s+=\s+([-\d.]+)\s+\+/-\s+([-\d.]+)', content)
        if not m:
            m = re.search(r'TOTAL\s+=\s+([-\d.]+)\s+\+/-\s+([-\d.]+)', content)
        if m:
            result['mmpbsa_dg']     = float(m.group(1))
            result['mmpbsa_dg_std'] = float(m.group(2))
            log.info(f"  ✅ MM-PBSA ΔG_bind = "
                     f"{result['mmpbsa_dg']:.2f} ± {result['mmpbsa_dg_std']:.2f} kcal/mol")
        else:
            result['mmpbsa_dg']    = np.nan
            result['mmpbsa_error'] = 'parse_failed'
        return result

    def run(self, mol_dir, lig_resname='MOL'):
        if not self._available:
            return {'mmpbsa_dg': np.nan, 'mmpbsa_error': 'unavailable'}

        xtc_path = mol_dir / 'md_nopbc.xtc'
        if not xtc_path.exists():
            xtc_path = mol_dir / 'md.xtc'

        required = {
            'md.tpr':    mol_dir / 'md.tpr',
            'md.xtc':    xtc_path,
            'index.ndx': mol_dir / 'index.ndx',
            'topol.top': mol_dir / 'topol.top',
        }
        for name, path in required.items():
            if not path.exists():
                return {'mmpbsa_dg': np.nan, 'mmpbsa_error': f'missing_{name}'}

        ndx      = required['index.ndx']
        prot_idx = self._get_ndx_group_index(ndx, 'Protein')
        lig_idx  = self._get_ndx_group_index(ndx, lig_resname)
        if lig_idx is None:
            for alt in ['LIG', 'UNL', 'MOL']:
                lig_idx = self._get_ndx_group_index(ndx, alt)
                if lig_idx is not None:
                    break
        if prot_idx is None or lig_idx is None:
            return {'mmpbsa_dg': np.nan, 'mmpbsa_error': 'group_not_found'}

        endframe   = self._detect_endframe(required['md.xtc'], mol_dir)
        mmpbsa_dir = mol_dir / 'mmpbsa'
        mmpbsa_dir.mkdir(exist_ok=True)

        inp = mmpbsa_dir / 'mmpbsa.in'
        out = mmpbsa_dir / 'FINAL_RESULTS_MMPBSA.dat'
        self._write_input(inp, endframe)

        cmd = [
            self.mmpbsa, '-O',
            '-i', str(inp), '-cs', str(required['md.tpr']),
            '-ct', str(required['md.xtc']), '-ci', str(ndx),
            '-cg', str(prot_idx), str(lig_idx),
            '-cp', str(required['topol.top']),
            '-o', str(out),
            '-eo', str(mmpbsa_dir / 'MMPBSA_energy_frames.csv'),
        ]
        try:
            _env = os.environ.copy()
            _env["OMP_NUM_THREADS"] = str(self.n_threads)
            _gmx_path = shutil.which(self.gmx)
            if _gmx_path:
                _env['PATH'] = str(Path(_gmx_path).parent) + os.pathsep + _env.get('PATH', '')
            log.info(f"  运行 MM-PBSA (frames {self.startframe}~{endframe} step {self.interval})...")
            r = subprocess.run(cmd, cwd=str(mmpbsa_dir), capture_output=True,
                               text=True, timeout=14400, env=_env)
            if r.returncode != 0:
                log.warning(f"  gmx_MMPBSA 失败 (exit={r.returncode})")
                return {'mmpbsa_dg': np.nan, 'mmpbsa_error': r.stderr[-200:]}
            return self._parse_results(out)
        except subprocess.TimeoutExpired:
            return {'mmpbsa_dg': np.nan, 'mmpbsa_error': 'timeout'}
        except Exception as e:
            return {'mmpbsa_dg': np.nan, 'mmpbsa_error': str(e)[:200]}


# ============================================================================
# Part 4: GROMACS MD 模拟模块 (v5 重构)
# ============================================================================

class GMXMDSimulation:
    """GROMACS 蛋白-配体复合物 MD 模拟流水线 (v5)"""

    _MDP = {
        'em': """\
; Energy Minimization
integrator               = steep
emtol                    = 1000.0
emstep                   = 0.005
nsteps                   = 50000
nstlist                  = 40
cutoff-scheme            = Verlet
ns_type                  = grid
pbc                      = xyz
coulombtype              = PME
rcoulomb                 = 1.2
rvdw                     = 1.2
DispCorr                 = EnerPres
""",
        'nvt': """\
; NVT Equilibration — 100 ps
define = -DPOSRES
integrator               = md
nsteps                   = 250000
dt                       = 0.002
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstxout-compressed       = 5000
nstenergy                = 5000
nstlog                   = 500
continuation             = no
constraint-algorithm     = lincs
constraints              = h-bonds
lincs-iter               = 1
lincs-order              = 4
cutoff-scheme            = Verlet
nstlist                  = 20
rcoulomb                 = 1.2
rvdw                     = 1.2
coulombtype              = PME
pme-order                = 4
fourierspacing           = 0.16
tcoupl                   = V-rescale
tc-grps                  = Protein_LIG  Water_and_ions
tau-t                    = 0.1          0.1
ref-t                    = 300          300
pcoupl                   = no
pbc                      = xyz
DispCorr                 = EnerPres
gen-vel                  = yes
gen-temp                 = 300
gen-seed                 = -1
""",
        'npt': """\
; NPT Equilibration — 100 ps
define = -DPOSRES
integrator               = md
nsteps                   = 500000
dt                       = 0.002
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstxout-compressed       = 5000
nstenergy                = 5000
nstlog                   = 500
continuation             = yes
constraint-algorithm     = lincs
constraints              = h-bonds
lincs-iter               = 1
lincs-order              = 4
cutoff-scheme            = Verlet
nstlist                  = 20
rcoulomb                 = 1.2
rvdw                     = 1.2
coulombtype              = PME
pme-order                = 4
fourierspacing           = 0.16
tcoupl                   = V-rescale
tc-grps                  = Protein_LIG  Water_and_ions
tau-t                    = 0.1          0.1
ref-t                    = 300          300
pcoupl                   = Parrinello-Rahman
pcoupltype               = isotropic
tau-p                    = 2.0
ref-p                    = 1.0
compressibility          = 4.5e-5
refcoord-scaling         = com
pbc                      = xyz
DispCorr                 = EnerPres
gen-vel                  = no
""",
    }

    def __init__(self, receptor_pdb, work_dir='md_work',
                 gmx_executable='gmx', acpype_executable='acpype',
                 forcefield='amber99sb-ildn', water_model='tip3p',
                 box_type='dodecahedron', box_distance=1.2,
                 ion_concentration=0.15, n_threads=8,
                 gpu_id='0', center_protein=False):
        self.receptor_pdb  = Path(receptor_pdb)
        self.work_dir      = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.gmx           = gmx_executable
        self.acpype        = acpype_executable
        self.forcefield    = forcefield
        self.water_model   = water_model
        self.box_type      = box_type
        self.box_distance  = box_distance
        self.box_center    = None
        self.ion_conc      = ion_concentration
        self.n_threads     = n_threads
        self.gpu_id        = gpu_id
        # ★ FIX-v5-3: 读取 center_protein 配置
        self.center_protein = center_protein
        self._gmx_ok       = self._check_gmx()
        self._mmpbsa_calc  = None
        self.md_total_time = 100
        self.stability_check_enabled = True
        self.stability_threshold = 5.0
        self.stability_frame_limit = 20
        # ★ FIX-v5-4: 口袋距离阈值 (Å)
        self.pocket_cutoff_angstrom = 10.0

    # ─── 工具方法 ───────────────────────────────────

    def _check_gmx(self):
        try:
            r = subprocess.run([self.gmx, '--version'], capture_output=True, timeout=10)
            if r.returncode == 0:
                combined = (r.stdout.decode(errors='ignore') + r.stderr.decode(errors='ignore'))
                for line in combined.split('\n'):
                    if 'GROMACS' in line or 'gmx' in line.lower():
                        log.info(f"GROMACS 可用: {line.strip()}")
                        break
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        log.warning("⚠️  GROMACS 不可用，MD 步骤将跳过")
        return False

    def _run(self, args, cwd, stdin='', timeout=86400, label=''):
        cmd = [self.gmx] + args
        tag = label or args[0]
        log.debug(f"  [{tag}] {' '.join(cmd)}")
        result = subprocess.run(
            cmd, cwd=str(cwd), input=stdin.encode(),
            capture_output=True, timeout=timeout)
        if result.returncode != 0:
            stderr = result.stderr.decode(errors='ignore')
            stdout = result.stdout.decode(errors='ignore')
            raise RuntimeError(
                f"gmx {tag} 失败 (exit {result.returncode})\n"
                f"--- STDERR (last 2000) ---\n{stderr[-2000:]}\n"
                f"--- STDOUT (last 800) ---\n{stdout[-800:]}")
        return result

    def _write_mdp(self, name, path):
        path.write_text(self._MDP[name])

    @staticmethod
    def _count_atoms_in_gro(gro):
        lines = gro.read_text().splitlines()
        return int(lines[1].strip())

    @staticmethod
    def _read_gro_coords(gro):
        lines = gro.read_text().splitlines()
        n = int(lines[1].strip())
        return lines[2: 2 + n]

    @staticmethod
    def _split_itp(itp_path):
        content = itp_path.read_text()
        lines   = content.splitlines(keepends=True)
        atomtypes_lines = []
        main_lines      = []
        in_atomtypes = False
        for line in lines:
            stripped = line.strip()
            if re.match(r'\[\s*atomtypes\s*\]', stripped):
                in_atomtypes = True
                atomtypes_lines.append(line)
            elif in_atomtypes:
                if re.match(r'\[\s*\w', stripped):
                    in_atomtypes = False
                    main_lines.append(line)
                else:
                    atomtypes_lines.append(line)
            else:
                main_lines.append(line)
        return ''.join(atomtypes_lines), ''.join(main_lines)

    @staticmethod
    def _get_itp_moleculetype_name(itp_content):
        in_mol_section = False
        for line in itp_content.splitlines():
            stripped = line.strip()
            if re.match(r'\[\s*moleculetype\s*\]', stripped):
                in_mol_section = True
                continue
            if in_mol_section:
                if stripped.startswith(';') or not stripped:
                    continue
                if stripped.startswith('['):
                    break
                parts = stripped.split()
                if parts:
                    return parts[0]
        return None

    @staticmethod
    def _parse_xvg(xvg):
        vals = []
        if not xvg.exists():
            return vals
        for line in xvg.read_text().splitlines():
            line = line.strip()
            if line.startswith(('#', '@')) or not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    vals.append(float(parts[1]))
                except ValueError:
                    pass
        return vals

    # ─── Kabsch 对齐 ─────────────────────────────────

    @staticmethod
    def _read_ca_coords_pdb(pdb_path):
        coords = []
        for line in pdb_path.read_text().splitlines():
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                try:
                    x = float(line[30:38]) / 10.0
                    y = float(line[38:46]) / 10.0
                    z = float(line[46:54]) / 10.0
                    coords.append([x, y, z])
                except (ValueError, IndexError):
                    continue
        return np.array(coords) if coords else np.empty((0, 3))

    @staticmethod
    def _read_ca_coords_gro(gro_path):
        lines = gro_path.read_text().splitlines()
        n = int(lines[1].strip())
        coords = []
        for line in lines[2:2 + n]:
            if len(line) >= 44:
                atom_name = line[10:15].strip()
                if atom_name == 'CA':
                    try:
                        x = float(line[20:28])
                        y = float(line[28:36])
                        z = float(line[36:44])
                        coords.append([x, y, z])
                    except (ValueError, IndexError):
                        continue
        return np.array(coords) if coords else np.empty((0, 3))

    @staticmethod
    def _kabsch_align(P, Q):
        cP = P.mean(axis=0)
        cQ = Q.mean(axis=0)
        Pc = P - cP
        Qc = Q - cQ
        H = Pc.T @ Qc
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        sign_mat = np.diag([1.0, 1.0, np.sign(d)])
        R = Vt.T @ sign_mat @ U.T
        t = cQ - R @ cP
        aligned = (R @ P.T).T + t
        rmsd = np.sqrt(np.mean(np.sum((Q - aligned) ** 2, axis=1)))
        return R, t, rmsd

    # ─── Step 1: 配体拓扑 (acpype) ────────────────────

    def prepare_ligand(self, smiles, mol_id, lig_dir):
        import hashlib
        lig_dir.mkdir(parents=True, exist_ok=True)

        _cache_key  = hashlib.md5(smiles.encode()).hexdigest()[:12]
        _cache_dir  = self.work_dir / f'_lig_cache_{_cache_key}'
        _cache_flag = _cache_dir / 'DONE'
        if _cache_flag.exists():
            _itp_files = list(_cache_dir.glob('*_GMX.itp'))
            _gro_files = list(_cache_dir.glob('*_GMX.gro'))
            if _itp_files and _gro_files:
                for _f in _cache_dir.iterdir():
                    if _f.is_file() and _f.name != 'DONE':
                        shutil.copy2(_f, lig_dir / _f.name)
                log.info(f"  [{mol_id}] ✅ 使用缓存拓扑 (key={_cache_key})")
                _itp = lig_dir / _itp_files[0].name
                _gro = lig_dir / _gro_files[0].name
                _top_files = list(lig_dir.glob('*_GMX.top'))
                return {'itp': _itp, 'gro': _gro,
                        'top': _top_files[0] if _top_files else None, 'charge': 0}

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            log.error(f"  [{mol_id}] SMILES 解析失败")
            return None
        mol = Chem.AddHs(mol)
        p = AllChem.ETKDGv3()
        p.randomSeed = 42
        if AllChem.EmbedMolecule(mol, p) == -1:
            AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
        sdf = lig_dir / f'{mol_id}.sdf'
        w = Chem.SDWriter(str(sdf)); w.write(mol); w.close()

        try:
            result = subprocess.run(
                [self.acpype, '-i', str(sdf), '-n', str(charge),
                 '-a', 'gaff2', '-o', 'gmx', '-b', mol_id],
                cwd=str(lig_dir), capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                log.error(f"  [{mol_id}] acpype 失败:\n{result.stderr[-800:]}")
                return None
        except FileNotFoundError:
            log.error(f"  [{mol_id}] acpype 未找到")
            return None
        except subprocess.TimeoutExpired:
            log.error(f"  [{mol_id}] acpype 超时")
            return None

        acpype_dir = lig_dir / f'{mol_id}.acpype'
        if not acpype_dir.exists():
            candidates = list(lig_dir.glob('*.acpype'))
            if candidates:
                acpype_dir = candidates[0]
            else:
                log.error(f"  [{mol_id}] acpype 输出目录未找到")
                return None

        itp_files = list(acpype_dir.glob('*_GMX.itp'))
        gro_files = list(acpype_dir.glob('*_GMX.gro'))
        top_files = list(acpype_dir.glob('*_GMX.top'))
        if not (itp_files and gro_files):
            log.error(f"  [{mol_id}] acpype 输出文件不完整")
            return None

        itp = itp_files[0]
        gro = gro_files[0]
        top = top_files[0] if top_files else None
        self._convert_gro_angstrom_to_nm(gro)
        log.info(f"  [{mol_id}] GRO 坐标单位已从 Å 转换为 nm")

        _cache_dir.mkdir(parents=True, exist_ok=True)
        for _f in lig_dir.iterdir():
            if _f.is_file():
                shutil.copy2(_f, _cache_dir / _f.name)
            elif _f.is_dir() and _f.suffix == '.acpype':
                for _af in _f.iterdir():
                    if _af.is_file():
                        shutil.copy2(_af, _cache_dir / _af.name)
        _cache_flag.write_text('ok')
        log.info(f"  [{mol_id}] 配体拓扑就绪: {itp.name}, {gro.name}")
        return {'itp': itp, 'gro': gro, 'top': top, 'charge': charge}

    @staticmethod
    def _convert_gro_angstrom_to_nm(gro):
        lines = gro.read_text().splitlines()
        n_atoms = int(lines[1].strip())
        coord_lines = lines[2: 2 + n_atoms]
        sample_vals = []
        for line in coord_lines[:5]:
            try:
                x = float(line[20:28])
                sample_vals.append(abs(x))
            except (ValueError, IndexError):
                pass
        if not sample_vals or max(sample_vals) <= 3.0:
            return
        new_lines = lines[:2]
        for line in coord_lines:
            try:
                prefix = line[:20]
                x = float(line[20:28]) / 10.0
                y = float(line[28:36]) / 10.0
                z = float(line[36:44]) / 10.0
                coord_str = f'{x:8.3f}{y:8.3f}{z:8.3f}'
                vel_str = line[44:] if len(line) > 44 else ''
                new_lines.append(prefix + coord_str + vel_str)
            except (ValueError, IndexError):
                new_lines.append(line)
        box_line = lines[2 + n_atoms]
        try:
            box_vals = box_line.split()
            new_box = '   '.join(f'{float(v)/10.0:.5f}' for v in box_vals)
            new_lines.append('   ' + new_box)
        except (ValueError, IndexError):
            new_lines.append(box_line)
        gro.write_text('\n'.join(new_lines) + '\n')

    # ─── Step 2: 蛋白拓扑 ────────────────────────────

    def prepare_protein(self, mol_dir):
        # ★ FIX-v5-3: 如果 center_protein=True，先居中蛋白到原点附近
        receptor_input = self.receptor_pdb
        if self.center_protein:
            centered_pdb = mol_dir / 'receptor_centered.pdb'
            try:
                self._run(
                    ['editconf', '-f', str(self.receptor_pdb),
                     '-o', str(centered_pdb), '-c', '-d', '0'],
                    cwd=mol_dir, label='editconf-center-protein')
                log.info(f"  ★ 蛋白已居中 (center_protein=True): {centered_pdb.name}")
                receptor_input = centered_pdb
            except Exception as e:
                log.warning(f"  ⚠️  蛋白居中失败，使用原始坐标: {e}")

        prot_gro = mol_dir / 'protein.gro'
        topol    = mol_dir / 'topol.top'
        posre    = mol_dir / 'posre.itp'
        self._run(
            ['pdb2gmx', '-f', str(receptor_input), '-o', str(prot_gro),
             '-p', str(topol), '-i', str(posre),
             '-ff', self.forcefield, '-water', self.water_model,
             '-ignh', '-nobackup'],
            cwd=mol_dir, stdin='1\n', label='pdb2gmx')
        log.info(f"  pdb2gmx 完成: {prot_gro}")
        return prot_gro, topol

    # ─── Step 3: PDBQT → GRO ─────────────────────────

    def _convert_pdbqt_to_gro(self, pdbqt, output_gro, lig_resname='LIG',
                               ref_gro=None, smiles='', prot_gro=None,
                               box_center=None):
        try:
            log.info(f"  转换 PDBQT → GRO: {pdbqt.name}")
            pdbqt_lines = pdbqt.read_text().splitlines()
            pdbqt_coords = []
            pdbqt_elements = []
            for line in pdbqt_lines:
                if not (line.startswith('ATOM') or line.startswith('HETATM')):
                    continue
                try:
                    x = float(line[30:38]) / 10.0
                    y = float(line[38:46]) / 10.0
                    z = float(line[46:54]) / 10.0
                    elem = line[76:78].strip() if len(line) > 76 else line[12:16].strip().lstrip('0123456789')[:2]
                    elem_upper = elem.upper().strip()
                    if elem_upper in ('H', 'HD', 'HN', 'HO'):
                        continue
                    pdbqt_coords.append([x, y, z])
                    pdbqt_elements.append(elem_upper[:1] if elem_upper else '?')
                except (ValueError, IndexError):
                    continue
            if not pdbqt_coords:
                log.warning(f"  PDBQT 中未找到坐标")
                return False

            log.info(f"  PDBQT 重原子: {len(pdbqt_coords)} 个，坐标范围 "
                     f"x=[{min(c[0] for c in pdbqt_coords):.3f}, "
                     f"{max(c[0] for c in pdbqt_coords):.3f}] nm")

            if prot_gro and prot_gro.exists() and self.receptor_pdb.exists():
                pdb_ca = self._read_ca_coords_pdb(self.receptor_pdb)
                gro_ca = self._read_ca_coords_gro(prot_gro)
                n_ca = min(len(pdb_ca), len(gro_ca))
                if n_ca >= 10:
                    R, t_vec, align_rmsd = self._kabsch_align(pdb_ca[:n_ca], gro_ca[:n_ca])
                    log.info(f"  坐标系对齐: {n_ca} 个 CA 原子, 对齐 RMSD={align_rmsd * 10:.3f} Å")
                    pdbqt_arr = np.array(pdbqt_coords)
                    pdbqt_aligned = (R @ pdbqt_arr.T).T + t_vec
                    pdbqt_coords = pdbqt_aligned.tolist()
                    new_center = pdbqt_aligned.mean(axis=0)
                    log.info(f"  对齐后配体中心(nm): [{new_center[0]:.3f}, "
                             f"{new_center[1]:.3f}, {new_center[2]:.3f}]")
                    prot_center = gro_ca.mean(axis=0)
                    dist = np.linalg.norm(new_center - prot_center) * 10
                    if dist > 30:
                        log.warning(f"  ⚠️  对齐后配体仍距蛋白中心 {dist:.1f} Å")
                    else:
                        log.info(f"  ✅ 对齐后配体距蛋白CA质心 {dist:.1f} Å（合理）")
                else:
                    log.warning(f"  ⚠️  CA 原子不足({n_ca})，跳过坐标系对齐！")

            if ref_gro is None or not ref_gro.exists():
                log.warning(f"  未提供参考 GRO")
                return False

            ref_lines = ref_gro.read_text().splitlines()
            n_ref = int(ref_lines[1].strip())
            ref_coord_lines = ref_lines[2:2 + n_ref]
            ref_coords  = []
            ref_atoms   = []
            ref_is_heavy = []
            for line in ref_coord_lines:
                if len(line) < 44:
                    continue
                atom_name = line[10:15].strip()
                x = float(line[20:28])
                y = float(line[28:36])
                z = float(line[36:44])
                ref_coords.append([x, y, z])
                ref_atoms.append(atom_name)
                first_char = atom_name.lstrip('0123456789')[:1].upper()
                ref_is_heavy.append(first_char != 'H')

            ref_heavy_idx    = [i for i, h in enumerate(ref_is_heavy) if h]
            ref_heavy_coords = np.array([ref_coords[i] for i in ref_heavy_idx])

            if len(ref_heavy_idx) != len(pdbqt_coords):
                n_common = min(len(ref_heavy_idx), len(pdbqt_coords))
                log.warning(f"  重原子数不匹配: PDBQT={len(pdbqt_coords)}, "
                            f"GRO重原子={len(ref_heavy_idx)}，取前{n_common}个")
                ref_heavy_idx    = ref_heavy_idx[:n_common]
                ref_heavy_coords = ref_heavy_coords[:n_common]
                pdbqt_coords     = pdbqt_coords[:n_common]

            pdbqt_arr = np.array(pdbqt_coords)
            pdbqt_center     = pdbqt_arr.mean(axis=0)
            ref_heavy_center = ref_heavy_coords.mean(axis=0)
            log.info(f"  PDBQT 配体中心(nm): {pdbqt_center}")
            log.info(f"  acpype GRO 重原子中心(nm): {ref_heavy_center}")

            translation = pdbqt_center - ref_heavy_center
            new_coords = [[c[0] + translation[0], c[1] + translation[1],
                           c[2] + translation[2]] for c in ref_coords]
            for ref_idx, pdbqt_xyz in zip(ref_heavy_idx, pdbqt_arr):
                new_coords[ref_idx] = pdbqt_xyz.tolist()

            final_center = np.mean([new_coords[i] for i in ref_heavy_idx], axis=0)
            log.info(f"  修正后配体中心(nm): {final_center}")

            lig_c = np.mean([new_coords[i] for i in ref_heavy_idx], axis=0)
            if box_center is not None:
                bc_nm = np.array(box_center) / 10.0
                offset = np.linalg.norm(bc_nm - lig_c)
                log.info(f"  配体中心距对接盒子中心(GROMACS坐标系): {offset*10:.1f} Å")
                if offset <= 30:
                    log.info(f"  ✅ 配体位置合理")
                else:
                    log.warning(f"  ⚠️  配体偏离对接盒子中心 {offset*10:.1f} Å")

            n_total_atoms = len(ref_coord_lines)
            new_lines = [
                f'Ligand from docking pose (direct PDBQT coords, {n_total_atoms} atoms)',
                f'{n_total_atoms:5d}'
            ]
            for i, line in enumerate(ref_coord_lines):
                if i >= len(new_coords):
                    new_lines.append(line)
                    continue
                prefix = line[:20]
                x, y, z = new_coords[i]
                coord_str = f'{x:8.3f}{y:8.3f}{z:8.3f}'
                suffix = line[44:] if len(line) > 44 else ''
                new_line = prefix[:5] + f'{lig_resname:>5s}' + prefix[10:20] + coord_str + suffix
                new_lines.append(new_line)

            box_line = ref_lines[2 + n_ref] if len(ref_lines) > 2 + n_ref else '   10.00000   10.00000   10.00000'
            new_lines.append(box_line)
            output_gro.write_text('\n'.join(new_lines) + '\n')
            log.info(f"  ✅ PDBQT→GRO 成功")
            return True
        except Exception as e:
            import traceback
            log.warning(f"  PDBQT→GRO 转换异常: {e}\n{traceback.format_exc()[-300:]}")
            return False

    # ─── Step 3b: 构建复合物 GRO ─────────────────────

    def build_complex(self, prot_gro, lig_info, mol_dir, topol):
        lig_gro = lig_info['gro']
        lig_itp = lig_info['itp']
        lig_coord_lines = self._read_gro_coords(lig_gro)
        if not lig_coord_lines:
            raise RuntimeError("配体 GRO 坐标行为空")
        lig_resname = lig_coord_lines[0][5:10].strip()
        log.info(f"  配体残基名: {lig_resname}")

        prot_lines  = prot_gro.read_text().splitlines()
        prot_natom  = int(prot_lines[1].strip())
        prot_coords = prot_lines[2: 2 + prot_natom]
        box_line    = prot_lines[2 + prot_natom]

        new_lig_lines = []
        for i, line in enumerate(lig_coord_lines):
            new_atom_num = prot_natom + i + 1
            new_line = line[:15] + f'{new_atom_num:5d}' + line[20:]
            new_lig_lines.append(new_line)

        complex_gro = mol_dir / 'complex.gro'
        total_atoms = prot_natom + len(lig_coord_lines)
        with open(complex_gro, 'w') as f:
            f.write(f'Complex: protein + {lig_resname}\n')
            f.write(f'{total_atoms:5d}\n')
            for line in prot_coords:
                f.write(line + '\n')
            for line in new_lig_lines:
                f.write(line + '\n')
            f.write(box_line + '\n')
        log.info(f"  complex.gro: 蛋白 {prot_natom} + 配体 {len(lig_coord_lines)} = {total_atoms} 原子")
        self._patch_topology(topol, lig_itp, lig_resname)
        return complex_gro

    def _patch_topology(self, topol, lig_itp, lig_resname):
        atomtypes_content, main_content = self._split_itp(lig_itp)
        main_itp_name      = lig_itp.name
        atomtypes_itp_name = lig_itp.stem + '_atomtypes.itp'
        itp_mol_name = self._get_itp_moleculetype_name(main_content)
        if itp_mol_name is None:
            itp_mol_name = lig_resname
        else:
            log.info(f"  ITP moleculetype 名称: {itp_mol_name}"
                     + (f" (GRO 残基名: {lig_resname})" if itp_mol_name != lig_resname else ""))

        if not main_content.strip():
            atomtypes_content = ''
            main_content = lig_itp.read_text()

        lig_itp.write_text(main_content)
        log.info(f"  主 itp 写回完成: {len(main_content.splitlines())} 行")

        atomtypes_itp_src = lig_itp.parent / atomtypes_itp_name
        if atomtypes_content.strip():
            atomtypes_itp_src.write_text(atomtypes_content)
            log.info(f"  atomtypes itp 写出: {atomtypes_itp_src.name}")

        dest_main_itp = topol.parent / main_itp_name
        shutil.copy2(lig_itp, dest_main_itp)
        if atomtypes_content.strip():
            shutil.copy2(atomtypes_itp_src, topol.parent / atomtypes_itp_name)

        for posre_name in [f'posre_{lig_resname}.itp', f'posre_{itp_mol_name}.itp',
                           'posre_LIG.itp', 'posre_UNL.itp', 'posre_MOL.itp']:
            posre_src = lig_itp.parent / posre_name
            if posre_src.exists():
                shutil.copy2(posre_src, topol.parent / posre_name)
                log.info(f"  posre itp 已复制: {posre_name}")
                break

        content = topol.read_text()
        if atomtypes_content.strip() and atomtypes_itp_name not in content:
            ff_pattern = re.compile(
                r'(#include\s+"[^"]*forcefield[^"]*\.itp"[^\n]*\n)', re.IGNORECASE)
            if ff_pattern.search(content):
                content = ff_pattern.sub(
                    r'\1; Ligand atom types\n#include "' + atomtypes_itp_name + '"\n',
                    content, count=1)
            else:
                content = f'; Ligand atom types\n#include "{atomtypes_itp_name}"\n\n' + content

        if main_itp_name not in content:
            insert_marker = '[ system ]'
            include_line  = f'\n; Ligand topology\n#include "{main_itp_name}"\n\n'
            if insert_marker in content:
                content = content.replace(insert_marker, include_line + insert_marker, 1)
            else:
                content = content.rstrip() + '\n' + include_line

        if not re.search(rf'(?m)^{re.escape(itp_mol_name)}\s+\d', content):
            if re.search(r'\[\s*molecules\s*\]', content):
                content = re.sub(
                    r'(\[\s*molecules\s*\][\s\S]*?)(\Z)',
                    lambda m: m.group(1).rstrip() + f'\n{itp_mol_name:<20s} 1\n', content)
            else:
                content += f'\n[ molecules ]\n{itp_mol_name:<20s} 1\n'

        topol.write_text(content)
        log.info(f"  topol.top 更新完成")

    # ─── Step 4: 溶剂化 + 离子 ───────────────────────

    def solvate_and_ionize(self, complex_gro, topol, mol_dir):
        box_gro = mol_dir / 'box.gro'
        self._run(
            ['editconf', '-f', str(complex_gro), '-o', str(box_gro),
             '-bt', self.box_type, '-d', str(self.box_distance), '-c'],
            cwd=mol_dir, label='editconf')
        self._validate_box_size(box_gro)

        solv_gro = mol_dir / 'solv.gro'
        self._run(
            ['solvate', '-cp', str(box_gro), '-cs', 'spc216.gro',
             '-o', str(solv_gro), '-p', str(topol)],
            cwd=mol_dir, label='solvate')
        self._fix_sol_count(solv_gro, topol)

        ions_mdp = mol_dir / 'ions.mdp'
        ions_mdp.write_text(
            'integrator=steep\nnsteps=0\ncutoff-scheme=Verlet\n'
            'coulombtype=PME\nrcoulomb=1.2\nrvdw=1.2\npbc=xyz\ncontinuation=yes\n')
        ions_tpr = mol_dir / 'ions.tpr'
        self._run(
            ['grompp', '-f', str(ions_mdp), '-c', str(solv_gro),
             '-p', str(topol), '-o', str(ions_tpr), '-maxwarn', '5', '-nobackup'],
            cwd=mol_dir, label='grompp-ions')

        ions_gro = mol_dir / 'ions.gro'
        self._run(
            ['genion', '-s', str(ions_tpr), '-o', str(ions_gro),
             '-p', str(topol), '-neutral', '-conc', str(self.ion_conc), '-nobackup'],
            cwd=mol_dir, stdin='SOL\n', label='genion')
        return ions_gro

    def _validate_box_size(self, box_gro, max_nm=50.0):
        last_line = box_gro.read_text().splitlines()[-1].strip()
        try:
            vals = [float(v) for v in last_line.split()[:3]]
            max_val = max(vals)
            log.info(f"  盒子向量: {vals[0]:.3f} x {vals[1]:.3f} x {vals[2]:.3f} nm")
            if max_val > max_nm:
                raise RuntimeError(f"盒子向量异常过大 ({max_val:.1f} nm)！")
            if max_val < 5.0:
                raise RuntimeError(f"盒子向量异常过小 ({max_val:.3f} nm)！")
        except (ValueError, IndexError) as e:
            log.warning(f"  无法解析盒子向量: {last_line} ({e})")

    def _fix_sol_count(self, solv_gro, topol):
        sol_count = 0
        lines = solv_gro.read_text().splitlines()
        for line in lines[2:]:
            if len(line) >= 10:
                resname = line[5:10].strip()
                if resname == 'SOL':
                    sol_count += 1
        n_sol = sol_count // 3
        MAX_REASONABLE_SOL = 500000
        try:
            box_vals = [float(v) for v in lines[-1].split()[:3]]
            vol_nm3  = box_vals[0] * box_vals[1] * box_vals[2]
            MAX_REASONABLE_SOL = int(vol_nm3 * 33.3 * 1.5)
        except Exception:
            pass
        if n_sol > MAX_REASONABLE_SOL:
            raise RuntimeError(f"异常水分子数: {n_sol}（上限 {MAX_REASONABLE_SOL}）")
        log.info(f"  solv.gro 中统计到 SOL 水分子: {n_sol} 个")
        if n_sol == 0:
            return
        content = topol.read_text()
        sol_pattern = re.compile(r'^(SOL\s+)(\d+)', re.MULTILINE)
        if sol_pattern.search(content):
            content = sol_pattern.sub(f'SOL                  {n_sol}', content)
        else:
            if re.search(r'\[\s*molecules\s*\]', content):
                content = re.sub(
                    r'(\[\s*molecules\s*\][\s\S]*?)(\Z)',
                    lambda m: m.group(1).rstrip() + f'\nSOL                  {n_sol}\n', content)
        topol.write_text(content)
        log.info(f"  topol.top SOL 数量已更新为: {n_sol}")

    # ─── Step 5: make_index ──────────────────────────

    def make_index(self, gro, mol_dir, lig_resname):
        ndx = mol_dir / 'index.ndx'
        result1 = subprocess.run(
            [self.gmx, 'make_ndx', '-f', str(gro), '-o', str(ndx)],
            cwd=str(mol_dir), input=b'q\n', capture_output=True, timeout=300)
        combined1 = (result1.stdout.decode(errors='ignore') + result1.stderr.decode(errors='ignore'))
        groups = {}
        max_idx = 0
        for line in combined1.split('\n'):
            m = re.match(r'\s*(\d+)\s+(\S+)\s*:', line)
            if m:
                idx, name = int(m.group(1)), m.group(2)
                groups[name] = idx
                max_idx = max(max_idx, idx)

        prot_idx  = groups.get('Protein')
        lig_idx   = groups.get(lig_resname)
        water_idx = groups.get('Water') or groups.get('SOL')
        ion_idx   = groups.get('Ion')
        water_ions_idx = groups.get('Water_and_ions')

        log.info(f"  make_ndx Step1: Protein={prot_idx}, {lig_resname}={lig_idx}, "
                 f"Water={water_idx}, Ion={ion_idx}, Water_and_ions={water_ions_idx}, "
                 f"max_group={max_idx}")

        if prot_idx is None or lig_idx is None:
            log.warning(f"  ⚠️  未能识别 Protein 或 {lig_resname} 组编号")
            return ndx

        combine_cmds = []
        next_idx = max_idx
        wai_source = water_ions_idx
        if wai_source is None:
            if water_idx is not None and ion_idx is not None:
                next_idx += 1
                combine_cmds += [f'{water_idx} | {ion_idx}', f'name {next_idx} Water_and_ions']
                wai_source = next_idx
            elif water_idx is not None:
                next_idx += 1
                combine_cmds += [f'{water_idx} | {water_idx}', f'name {next_idx} Water_and_ions']
                wai_source = next_idx

        next_idx += 1
        if wai_source is not None:
            combine_cmds += [f'! {wai_source}', f'name {next_idx} Protein_LIG']
        else:
            combine_cmds += [f'{prot_idx} | {lig_idx}', f'name {next_idx} Protein_LIG']
        prot_lig_new_idx = next_idx
        combine_cmds.append('q')

        result2 = subprocess.run(
            [self.gmx, 'make_ndx', '-f', str(gro), '-n', str(ndx), '-o', str(ndx)],
            cwd=str(mol_dir), input=('\n'.join(combine_cmds) + '\n').encode(),
            capture_output=True, timeout=3600)

        ndx_content = ndx.read_text() if ndx.exists() else ''
        if 'Protein_LIG' in ndx_content:
            log.info(f"  ✅ index.ndx 已创建 Protein_LIG 组 (编号={prot_lig_new_idx})")
        else:
            log.warning(f"  ⚠️  Protein_LIG 写入失败")
        if 'Water_and_ions' in ndx_content:
            log.info(f"  ✅ index.ndx 包含 Water_and_ions 组")
        return ndx

    # ─── 生产 MD MDP ─────────────────────────────────

    def _get_md_mdp(self, total_time_ns=100):
        nsteps = int(total_time_ns * 1000 / 0.002)
        return f"""\
; Production MD — {total_time_ns} ns
integrator               = md
nsteps                   = {nsteps}
dt                       = 0.002
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstxout-compressed       = 5000
compressed-x-grps        = System
nstenergy                = 5000
nstlog                   = 10000
continuation             = yes
constraint-algorithm     = lincs
constraints              = h-bonds
lincs-iter               = 1
lincs-order              = 4
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = 0.005
nstlist                  = 20
rcoulomb                 = 1.2
rvdw                     = 1.2
coulombtype              = PME
pme-order                = 4
fourierspacing           = 0.16
tcoupl                   = V-rescale
tc-grps                  = Protein_LIG  Water_and_ions
tau-t                    = 0.1          0.1
ref-t                    = 300          300
pcoupl                   = Parrinello-Rahman
pcoupltype               = isotropic
tau-p                    = 2.0
ref-p                    = 1.0
compressibility          = 4.5e-5
pbc                      = xyz
DispCorr                 = EnerPres
gen-vel                  = no
"""

    def _write_mdp_with_tcgrp_fallback(self, mdp_name, mdp_path, ndx):
        mdp_text    = self._MDP[mdp_name]
        ndx_content = ndx.read_text() if (ndx and ndx.exists()) else ''
        has_prot_lig   = 'Protein_LIG'   in ndx_content
        has_water_ions = 'Water_and_ions' in ndx_content
        if not has_prot_lig or not has_water_ions:
            mdp_text = mdp_text.replace(
                'tc-grps                  = Protein_LIG  Water_and_ions',
                'tc-grps                  = non-Water    Water')
        mdp_path.write_text(mdp_text)

    # ─── grompp + mdrun ──────────────────────────────

    def _grompp(self, mdp, gro, topol, tpr, mol_dir,
                ndx=None, ref_gro=None, cpt=None, maxwarn=5):
        args = ['grompp', '-f', str(mdp), '-c', str(gro), '-p', str(topol),
                '-o', str(tpr), '-maxwarn', str(maxwarn), '-nobackup']
        if ndx:     args += ['-n', str(ndx)]
        if ref_gro: args += ['-r', str(ref_gro)]
        if cpt:     args += ['-t', str(cpt)]
        self._run(args, cwd=mol_dir, label='grompp')

    def _mdrun(self, deffnm, mol_dir, timeout=36000):
        args  = ['mdrun', '-v', '-deffnm', deffnm, '-nobackup']
        is_em = (deffnm == 'em')
        has_gpu = (self.gpu_id is not None and
                   str(self.gpu_id).strip() != '' and
                   str(self.gpu_id).strip().lower() != 'none')
        if has_gpu and not is_em:
            gpu_args = ['-ntmpi', '1', '-ntomp', str(self.n_threads),
                        '-pin', 'on', '-nb', 'gpu', '-pme', 'gpu',
                        '-pmefft', 'gpu', '-bonded', 'gpu', '-update', 'gpu']
            if str(self.gpu_id).strip().isdigit():
                gpu_args += ['-gpu_id', str(self.gpu_id).strip()]
            args += gpu_args
        else:
            args += ['-ntmpi', '1', '-ntomp', str(self.n_threads),
                     '-pin', 'on', '-nb', 'cpu', '-pme', 'cpu']
        self._run(args, cwd=mol_dir, timeout=timeout, label=f'mdrun-{deffnm}')

    # =========================================================
    # ★★★ v5 核心重构: 口袋定义 + 轨迹分析 ★★★
    # =========================================================

    def _get_group_index(self, ndx, name):
        if not ndx.exists():
            return None
        content = ndx.read_text()
        groups  = re.findall(r'\[ (.+?) \]', content)
        for i, g in enumerate(groups):
            if g.strip() == name:
                return i
        return None

    # ─── ★ FIX-v5-1: MDAnalysis 口袋定义 ─────────────

    def _define_pocket_mdanalysis(self, tpr, traj, ndx, lig_resname,
                                   cutoff_angstrom=10.0):
        """
        ★ FIX-v5-1: 用 MDAnalysis 定义口袋残基, 写入 ndx 文件。
        完全绕开 gmx select 的兼容性问题。

        参数:
            cutoff_angstrom: 配体周围多少 Å 内的骨架原子算口袋 (默认 10 Å)

        返回:
            (pocket_ndx_path, n_pocket_atoms, pocket_residue_ids)  或 None
        """
        try:
            import MDAnalysis as mda
        except ImportError:
            log.warning("  MDAnalysis 未安装，无法用 Python 定义口袋")
            return None

        try:
            u = mda.Universe(str(tpr), str(traj))

            # 用第一帧定义口袋 (静态定义, 更稳定)
            u.trajectory[0]

            lig = u.select_atoms(f'resname {lig_resname}')
            if len(lig) == 0:
                log.warning(f"  MDAnalysis: 未找到配体 resname={lig_resname}")
                return None

            # 选择配体周围 cutoff_angstrom 内的蛋白骨架原子的完整残基的骨架
            pocket_sel = (f'(backbone and around {cutoff_angstrom} '
                          f'resname {lig_resname}) '
                          f'or (backbone and byres (around {cutoff_angstrom} '
                          f'resname {lig_resname}))')
            # 更简洁可靠的选择: 先选附近残基, 再取骨架
            pocket = u.select_atoms(
                f'backbone and same residue as '
                f'(protein and around {cutoff_angstrom} resname {lig_resname})')

            if len(pocket) == 0:
                # 尝试更宽松的选择
                pocket = u.select_atoms(
                    f'backbone and around {cutoff_angstrom + 5.0} resname {lig_resname}')

            if len(pocket) < 20:
                log.warning(f"  MDAnalysis: 口袋原子数过少 ({len(pocket)}), "
                            f"尝试增大截断到 {cutoff_angstrom + 5} Å")
                pocket = u.select_atoms(
                    f'backbone and same residue as '
                    f'(protein and around {cutoff_angstrom + 5.0} resname {lig_resname})')

            if len(pocket) < 10:
                log.warning(f"  MDAnalysis: 口袋定义失败, 仅找到 {len(pocket)} 个原子")
                return None

            # 获取口袋残基信息
            pocket_resids = sorted(set(pocket.resids))

            # 写入 ndx 格式
            # GROMACS ndx 的原子编号是 1-based
            pocket_indices = pocket.indices + 1  # MDAnalysis 是 0-based

            pocket_ndx = Path(str(ndx)).parent / 'index_pocket.ndx'

            # 先复制原始 ndx 内容
            with open(pocket_ndx, 'w') as f:
                if ndx.exists():
                    f.write(ndx.read_text())
                    f.write('\n')

                # 写入 Pocket 组
                f.write('[ Pocket ]\n')
                for i, idx in enumerate(pocket_indices):
                    f.write(f'{idx:8d}')
                    if (i + 1) % 15 == 0:
                        f.write('\n')
                f.write('\n')

            log.info(f"  ✅ [MDAnalysis] 口袋组 Pocket 已定义: "
                     f"{len(pocket)} 个骨架原子, "
                     f"{len(pocket_resids)} 个残基, "
                     f"cutoff={cutoff_angstrom} Å")
            log.info(f"     口袋残基范围: {min(pocket_resids)}-{max(pocket_resids)}")

            return pocket_ndx, len(pocket), pocket_resids

        except Exception as e:
            import traceback
            log.warning(f"  MDAnalysis 口袋定义异常: {e}\n"
                        f"{traceback.format_exc()[-300:]}")
            return None

    # ─── ★ FIX-v5-2: gmx select 后备 (两步法) ────────

    def _define_pocket_gmx_select(self, tpr, traj, ndx, lig_resname,
                                    cutoff_nm=1.0):
        """
        gmx select 后备方案: 不使用命名语法，用两步法。
        Step 1: gmx select 输出无名组
        Step 2: 手动重命名为 Pocket
        """
        pocket_ndx = Path(str(ndx)).parent / 'index_pocket.ndx'
        pocket_tmp = Path(str(ndx)).parent / 'pocket_raw.ndx'

        try:
            # 不用命名语法, 直接输出选择结果
            sel_str = (f'group "Backbone" and same residue as '
                       f'within {cutoff_nm} of group "{lig_resname}"')
            self._run(
                ['select',
                 '-s',      str(tpr),
                 '-f',      str(traj),
                 '-n',      str(ndx),
                 '-on',     str(pocket_tmp),
                 '-select', sel_str,
                 '-b',      '0',
                 '-e',      '0'],
                cwd=str(Path(tpr).parent),
                label='select-pocket-fallback')

            if not pocket_tmp.exists() or pocket_tmp.stat().st_size < 50:
                log.warning(f"  gmx select 后备也失败: 输出文件为空")
                return None

            # 读取输出, 把组名重命名为 Pocket
            raw_content = pocket_tmp.read_text()
            # gmx select 可能输出 [ Selection_1 ] 或 [ selection_1 ]
            renamed = re.sub(
                r'\[\s*[Ss]election[_ ]\d+\s*\]',
                '[ Pocket ]',
                raw_content)

            # 合并原始 ndx 和 pocket ndx
            with open(pocket_ndx, 'w') as f:
                f.write(ndx.read_text())
                f.write('\n')
                f.write(renamed)

            # 验证
            merged = pocket_ndx.read_text()
            if '[ Pocket ]' in merged:
                # 计算原子数
                pocket_section = merged.split('[ Pocket ]')[1]
                next_group = pocket_section.find('[')
                if next_group > 0:
                    pocket_section = pocket_section[:next_group]
                n_atoms = len(pocket_section.split())
                log.info(f"  ✅ [gmx select 后备] Pocket 组已定义: {n_atoms} 个原子")
                return pocket_ndx, n_atoms, []
            else:
                log.warning(f"  gmx select 后备: Pocket 组名不在输出中")
                return None

        except Exception as e:
            log.warning(f"  gmx select 后备失败: {e}")
            return None

    # ─── ★ FIX-v5-5/6: MDAnalysis 直接分析轨迹 ───────

    def _analyze_trajectory_mdanalysis(self, mol_dir, lig_resname,
                                        pocket_cutoff=10.0):
        """
        ★ FIX-v5-6: 完全用 MDAnalysis 做轨迹分析的兜底方案。
        当所有 GROMACS 工具分析都失败时使用。
        计算: 配体 RMSD (口袋拟合)、COM 距离 (口袋参照)、氢键。
        """
        try:
            import MDAnalysis as mda
            from MDAnalysis.analysis import rms, distances
            from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
                HydrogenBondAnalysis as HBA)
        except ImportError:
            log.error("  MDAnalysis 未安装, 无法执行兜底分析")
            return None

        tpr = mol_dir / 'md.tpr'
        xtc_nopbc = mol_dir / 'md_nopbc.xtc'
        xtc = xtc_nopbc if xtc_nopbc.exists() else mol_dir / 'md.xtc'

        if not tpr.exists() or not xtc.exists():
            return None

        result = {}
        try:
            u = mda.Universe(str(tpr), str(xtc))
            lig = u.select_atoms(f'resname {lig_resname}')
            if len(lig) == 0:
                log.warning(f"  MDAnalysis 兜底: 未找到配体 {lig_resname}")
                return None

            # 定义口袋 (用第一帧)
            u.trajectory[0]
            pocket = u.select_atoms(
                f'backbone and same residue as '
                f'(protein and around {pocket_cutoff} resname {lig_resname})')
            if len(pocket) < 20:
                pocket = u.select_atoms('backbone')
                log.warning(f"  MDAnalysis 兜底: 口袋原子不足, 使用整体骨架")
                is_pocket = False
            else:
                is_pocket = True
                log.info(f"  MDAnalysis 兜底: 口袋定义 {len(pocket)} 个骨架原子")

            # --- 配体 RMSD (拟合口袋) ---
            ref_pocket_pos = pocket.positions.copy()
            ref_lig_pos    = lig.positions.copy()

            rmsd_vals = []
            com_dists = []

            for ts in u.trajectory:
                # 拟合口袋到参考结构
                R, rmsd_fit = mda.analysis.align.rotation_matrix(
                    pocket.positions, ref_pocket_pos)
                # 应用旋转+平移到整个系统
                mobile_coords = u.atoms.positions - pocket.positions.mean(axis=0)
                u.atoms.positions = mobile_coords @ R.T + ref_pocket_pos.mean(axis=0)

                # 配体 RMSD
                lig_rmsd = np.sqrt(np.mean(
                    np.sum((lig.positions - ref_lig_pos) ** 2, axis=1)))
                rmsd_vals.append(lig_rmsd)

                # COM 距离
                lig_com = lig.center_of_mass()
                pocket_com = pocket.center_of_mass()
                com_dist = np.linalg.norm(lig_com - pocket_com)
                com_dists.append(com_dist)

            result['rmsd_mean'] = float(np.mean(rmsd_vals))
            result['rmsd_std']  = float(np.std(rmsd_vals))
            result['rmsd_max']  = float(np.max(rmsd_vals))
            log.info(f"  MDAnalysis 兜底 配体RMSD: "
                     f"{result['rmsd_mean']:.2f} ± {result['rmsd_std']:.2f} Å")

            result['com_distance_mean']  = float(np.mean(com_dists))
            result['com_distance_std']   = float(np.std(com_dists))
            result['com_distance_final'] = float(com_dists[-1])
            result['com_distance_min']   = float(np.min(com_dists))
            result['com_distance_max']   = float(np.max(com_dists))
            com_ref_label = "Pocket" if is_pocket else "Backbone"
            log.info(f"  MDAnalysis 兜底 COM({com_ref_label}): "
                     f"{result['com_distance_mean']:.2f} ± "
                     f"{result['com_distance_std']:.2f} Å")

            # --- 氢键 ---
            try:
                u2 = mda.Universe(str(tpr), str(xtc))
                lig_sel = f'resname {lig_resname}'
                pocket_sel = (f'protein and around {pocket_cutoff} '
                              f'resname {lig_resname}')
                hbonds = HBA(
                    universe=u2, between=[[pocket_sel, lig_sel]],
                    d_a_cutoff=3.5, d_h_a_angle_cutoff=120,
                    update_selections=True)
                hbonds.run(step=10)
                counts = hbonds.count_by_time()
                if counts is not None and len(counts) > 0:
                    result['hbond_mean'] = float(np.mean(counts))
                    result['hbond_max']  = float(np.max(counts))
                    result['hbond_std']  = float(np.std(counts))
                    log.info(f"  MDAnalysis 兜底 氢键: "
                             f"{result['hbond_mean']:.2f} ± "
                             f"{result['hbond_std']:.2f}")
            except Exception as e_hb:
                log.warning(f"  MDAnalysis 兜底 氢键失败: {e_hb}")
                result['hbond_mean'] = np.nan

            # Retention 评分
            com_ceiling  = 8.0 if is_pocket else 20.0
            rmsd_ceiling = 5.0
            com_mean  = result.get('com_distance_mean', np.nan)
            rmsd_mean = result.get('rmsd_mean', np.nan)
            if not (math.isnan(com_mean) or math.isnan(rmsd_mean)):
                com_score  = max(0, min(1, 1 - com_mean / com_ceiling))
                rmsd_score = max(0, min(1, 1 - rmsd_mean / rmsd_ceiling))
                result['ligand_retention'] = round(
                    0.6 * com_score + 0.4 * rmsd_score, 4)
            result['pocket_ok'] = is_pocket

            return result

        except Exception as e:
            import traceback
            log.error(f"  MDAnalysis 兜底分析异常: {traceback.format_exc()[-500:]}")
            return None

    # =========================================================
    # 轨迹分析主函数 v5
    # =========================================================

    def analyze_trajectory(self, mol_dir, lig_resname='LIG'):
        """
        轨迹分析 v5 — 口袋定义优先使用 MDAnalysis, gmx select 作后备。

        ★ FIX-v5-1: MDAnalysis 定义口袋 (主路径)
        ★ FIX-v5-2: gmx select 两步法 (后备)
        ★ FIX-v5-3: center_protein 支持
        ★ FIX-v5-4: 口袋截断 10 Å
        ★ FIX-v5-5: COM 距离口袋参照
        ★ FIX-v5-6: MDAnalysis 全兜底分析
        ★ FIX-v5-7: 口袋原子数校验 (≥20)
        """
        result = {}
        tpr = mol_dir / 'md.tpr'
        xtc = mol_dir / 'md.xtc'
        ndx = mol_dir / 'index.ndx'

        nan_defaults = {
            'rmsd_mean': np.nan, 'rmsd_std': np.nan, 'rmsd_max': np.nan,
            'backbone_rmsd_mean': np.nan, 'backbone_rmsd_std': np.nan,
            'pocket_rmsd_mean': np.nan, 'pocket_rmsd_std': np.nan,
            'com_distance_mean': np.nan, 'com_distance_std': np.nan,
            'com_distance_final': np.nan, 'com_distance_min': np.nan,
            'rmsf_mean': np.nan, 'hbond_mean': np.nan, 'rg_mean': np.nan,
            'ligand_retention': np.nan,
        }

        if not tpr.exists() or not xtc.exists():
            log.warning(f"  轨迹文件不存在: {mol_dir}")
            return nan_defaults

        # ── trjconv 去周期 ─────────────────────────────────
        ndx_content = ndx.read_text() if ndx.exists() else ''
        center_grp  = 'Protein_LIG' if 'Protein_LIG' in ndx_content else 'Protein'
        if center_grp == 'Protein':
            log.warning(f"  ⚠️  Protein_LIG 不在 index.ndx，trjconv 居中改用 Protein")

        xtc_nopbc = mol_dir / 'md_nopbc.xtc'
        if not xtc_nopbc.exists():
            try:
                self._run(
                    ['trjconv', '-s', str(tpr), '-f', str(xtc),
                     '-o', str(xtc_nopbc), '-n', str(ndx),
                     '-pbc', 'mol', '-center'],
                    cwd=mol_dir, stdin=f'{center_grp}\nSystem\n',
                    label='trjconv-pbc')
            except Exception as e:
                log.warning(f"  trjconv 去除 PBC 失败，使用原始轨迹: {e}")
                xtc_nopbc = xtc
        traj = xtc_nopbc

        # ══════════════════════════════════════════════════
        # ★★★ 口袋定义: MDAnalysis 优先, gmx select 后备 ★★★
        # ══════════════════════════════════════════════════
        pocket_ndx = None
        pocket_ok  = False
        n_pocket_atoms = 0

        # 方法 1: MDAnalysis (主路径) ★ FIX-v5-1
        log.info(f"  [口袋定义] 尝试 MDAnalysis (cutoff={self.pocket_cutoff_angstrom} Å)...")
        mda_result = self._define_pocket_mdanalysis(
            tpr, traj, ndx, lig_resname,
            cutoff_angstrom=self.pocket_cutoff_angstrom)
        if mda_result is not None:
            pocket_ndx, n_pocket_atoms, pocket_resids = mda_result
            if n_pocket_atoms >= 20:  # ★ FIX-v5-7: 校验最小原子数
                pocket_ok = True
            else:
                log.warning(f"  MDAnalysis 口袋原子数过少 ({n_pocket_atoms}), 尝试 gmx select")

        # 方法 2: gmx select 两步法 (后备) ★ FIX-v5-2
        if not pocket_ok:
            log.info(f"  [口袋定义] 尝试 gmx select 后备 (两步法)...")
            cutoff_nm = self.pocket_cutoff_angstrom / 10.0
            gmx_result = self._define_pocket_gmx_select(
                tpr, traj, ndx, lig_resname, cutoff_nm=cutoff_nm)
            if gmx_result is not None:
                pocket_ndx, n_pocket_atoms, _ = gmx_result
                if n_pocket_atoms >= 20:
                    pocket_ok = True
                else:
                    log.warning(f"  gmx select 口袋原子数过少 ({n_pocket_atoms})")

        if not pocket_ok:
            log.warning(f"  ⚠️  所有口袋定义方法均失败, 回退整体骨架")

        # 选择拟合组和 ndx 文件
        fit_grp = 'Pocket' if pocket_ok else 'Backbone'
        fit_ndx = pocket_ndx if pocket_ok else ndx
        log.info(f"  配体 RMSD 拟合组: {fit_grp} ({n_pocket_atoms} 原子)")

        # ══════════════════════════════════════════════════
        # 1. 配体 RMSD — 拟合口袋骨架
        # ══════════════════════════════════════════════════
        rmsd_xvg = mol_dir / 'ligand_rmsd.xvg'
        try:
            self._run(
                ['rms', '-s', str(tpr), '-f', str(traj),
                 '-o', str(rmsd_xvg), '-n', str(fit_ndx), '-tu', 'ns'],
                cwd=mol_dir,
                stdin=f'{fit_grp}\n{lig_resname}\n',
                label='rms-ligand')
            rmsd_vals_nm = self._parse_xvg(rmsd_xvg)
            if rmsd_vals_nm:
                rmsd_vals = [v * 10.0 for v in rmsd_vals_nm]
                result['rmsd_mean']   = float(np.mean(rmsd_vals))
                result['rmsd_std']    = float(np.std(rmsd_vals))
                result['rmsd_max']    = float(np.max(rmsd_vals))
                result['rmsd_values'] = rmsd_vals
                log.info(f"  配体 RMSD (fit={fit_grp}): "
                         f"{result['rmsd_mean']:.2f} ± {result['rmsd_std']:.2f} Å")

                # 稳定性熔断检查
                if self.stability_check_enabled:
                    if len(rmsd_vals) >= self.stability_frame_limit:
                        early_rmsd = np.mean(rmsd_vals[:self.stability_frame_limit])
                        if early_rmsd > self.stability_threshold:
                            log.warning(f"  ⚠️  配体 RMSD 熔断: 前 {self.stability_frame_limit} "
                                        f"帧平均 = {early_rmsd:.2f} Å > {self.stability_threshold} Å")
                            with open(mol_dir / "status.txt", "w") as f:
                                f.write("UNSTABLE")
                            return None
        except Exception as e:
            log.warning(f"  配体 RMSD 分析失败: {e}")
            result.update({'rmsd_mean': np.nan, 'rmsd_std': np.nan, 'rmsd_max': np.nan})

        # ══════════════════════════════════════════════════
        # 2. COM Distance — ★ FIX-v5-5: 配体质心 ↔ 口袋质心
        # ══════════════════════════════════════════════════
        com_xvg = mol_dir / 'com_dist.xvg'
        try:
            if pocket_ok:
                select_cmd  = f'com of group "Pocket" plus com of group "{lig_resname}"'
                ndx_for_com = pocket_ndx
                com_ref_label = "Pocket"
            else:
                select_cmd  = f'com of group "Protein" plus com of group "{lig_resname}"'
                ndx_for_com = ndx
                com_ref_label = "Protein"

            self._run([
                'distance',
                '-f', str(traj),
                '-s', str(tpr),
                '-n', str(ndx_for_com),
                '-select', select_cmd,
                '-oall', str(com_xvg),
                '-nobackup'
            ], cwd=mol_dir, label='com-dist')

            com_vals_nm = self._parse_xvg(com_xvg)
            if com_vals_nm:
                com_ang = [v * 10.0 for v in com_vals_nm]
                result['com_distance_mean']  = float(np.mean(com_ang))
                result['com_distance_std']   = float(np.std(com_ang))
                result['com_distance_final'] = float(com_ang[-1])
                result['com_distance_min']   = float(np.min(com_ang))
                result['com_distance_max']   = float(np.max(com_ang))
                log.info(f"  COM Distance (ref={com_ref_label}): "
                         f"{result['com_distance_mean']:.2f} ± "
                         f"{result['com_distance_std']:.2f} Å "
                         f"(末帧={result['com_distance_final']:.2f} Å)")
                if pocket_ok and result['com_distance_mean'] > 8.0:
                    log.warning(f"  ⚠️  配体-口袋 COM 距离过大，配体可能已脱离口袋")
                elif not pocket_ok and result['com_distance_mean'] > 15.0:
                    log.warning(f"  ⚠️  配体-蛋白 COM 距离过大")
            else:
                log.warning(f"  COM Distance: 解析 xvg 失败")
        except Exception as e:
            log.warning(f"  COM Distance (gmx distance) 失败: {e}")
            # ★ FIX-v5-5: MDAnalysis 直接计算 COM 距离
            if 'com_distance_mean' not in result:
                log.info(f"  尝试 MDAnalysis 计算 COM 距离...")
                try:
                    import MDAnalysis as mda
                    u = mda.Universe(str(tpr), str(traj))
                    lig = u.select_atoms(f'resname {lig_resname}')
                    if pocket_ok:
                        ref_grp = u.select_atoms(
                            f'backbone and same residue as '
                            f'(protein and around {self.pocket_cutoff_angstrom} '
                            f'resname {lig_resname})')
                        com_ref_label = "Pocket"
                    else:
                        ref_grp = u.select_atoms('protein')
                        com_ref_label = "Protein"

                    com_dists = []
                    for ts in u.trajectory:
                        d = np.linalg.norm(
                            lig.center_of_mass() - ref_grp.center_of_mass())
                        com_dists.append(d)

                    result['com_distance_mean']  = float(np.mean(com_dists))
                    result['com_distance_std']   = float(np.std(com_dists))
                    result['com_distance_final'] = float(com_dists[-1])
                    result['com_distance_min']   = float(np.min(com_dists))
                    result['com_distance_max']   = float(np.max(com_dists))
                    log.info(f"  COM Distance [MDAnalysis] (ref={com_ref_label}): "
                             f"{result['com_distance_mean']:.2f} ± "
                             f"{result['com_distance_std']:.2f} Å")
                except Exception as e2:
                    log.warning(f"  MDAnalysis COM 也失败: {e2}")
                    result.update({
                        'com_distance_mean': np.nan, 'com_distance_std': np.nan,
                        'com_distance_final': np.nan, 'com_distance_min': np.nan})

        # ══════════════════════════════════════════════════
        # 3. Pocket RMSD
        # ══════════════════════════════════════════════════
        pocket_rmsd_xvg = mol_dir / 'pocket_rmsd.xvg'
        pocket_computed = False

        if pocket_ok:
            try:
                self._run(
                    ['rms', '-s', str(tpr), '-f', str(traj),
                     '-o', str(pocket_rmsd_xvg), '-n', str(pocket_ndx), '-tu', 'ns'],
                    cwd=mol_dir, stdin='Pocket\nPocket\n', label='rms-pocket')
                pocket_vals_nm = self._parse_xvg(pocket_rmsd_xvg)
                if pocket_vals_nm:
                    pocket_vals = [v * 10.0 for v in pocket_vals_nm]
                    result['pocket_rmsd_mean'] = float(np.mean(pocket_vals))
                    result['pocket_rmsd_std']  = float(np.std(pocket_vals))
                    result['pocket_rmsd_max']  = float(np.max(pocket_vals))
                    pocket_computed = True
                    log.info(f"  Pocket RMSD ({self.pocket_cutoff_angstrom}Å shell): "
                             f"{result['pocket_rmsd_mean']:.2f} ± "
                             f"{result['pocket_rmsd_std']:.2f} Å")
            except Exception as e:
                log.warning(f"  Pocket RMSD 计算失败: {e}")

        # 整体骨架 RMSD（参考值 + Pocket 备用）
        backbone_rmsd_xvg = mol_dir / 'backbone_rmsd.xvg'
        try:
            self._run(
                ['rms', '-s', str(tpr), '-f', str(traj),
                 '-o', str(backbone_rmsd_xvg), '-n', str(ndx), '-tu', 'ns'],
                cwd=mol_dir, stdin='Backbone\nBackbone\n', label='rms-backbone')
            bb_vals_nm = self._parse_xvg(backbone_rmsd_xvg)
            if bb_vals_nm:
                bb_vals = [v * 10.0 for v in bb_vals_nm]
                result['backbone_rmsd_mean'] = float(np.mean(bb_vals))
                result['backbone_rmsd_std']  = float(np.std(bb_vals))
                log.info(f"  整体骨架 RMSD (仅参考，不计入评分): "
                         f"{result['backbone_rmsd_mean']:.2f} ± "
                         f"{result['backbone_rmsd_std']:.2f} Å")
                if not pocket_computed:
                    result['pocket_rmsd_mean'] = result['backbone_rmsd_mean']
                    result['pocket_rmsd_std']  = result['backbone_rmsd_std']
                    log.warning(f"  ⚠️  Pocket RMSD 使用整体骨架 RMSD 替代")
        except Exception as e:
            log.warning(f"  整体骨架 RMSD 失败: {e}")
            result.update({'backbone_rmsd_mean': np.nan, 'backbone_rmsd_std': np.nan})
            if not pocket_computed:
                result.update({'pocket_rmsd_mean': np.nan, 'pocket_rmsd_std': np.nan})

        # ══════════════════════════════════════════════════
        # 4. RMSF（辅助参考）
        # ══════════════════════════════════════════════════
        rmsf_xvg = mol_dir / 'backbone_rmsf.xvg'
        try:
            self._run(
                ['rmsf', '-s', str(tpr), '-f', str(traj),
                 '-o', str(rmsf_xvg), '-n', str(ndx), '-res'],
                cwd=mol_dir, stdin='Backbone\n', label='rmsf')
            rmsf_vals_nm = self._parse_xvg(rmsf_xvg)
            if rmsf_vals_nm:
                rmsf_vals = [v * 10.0 for v in rmsf_vals_nm]
                result['rmsf_mean'] = float(np.mean(rmsf_vals))
                result['rmsf_max']  = float(np.max(rmsf_vals))
                log.info(f"  RMSF: {result['rmsf_mean']:.2f} Å (max={result['rmsf_max']:.2f} Å)")
        except Exception as e:
            log.warning(f"  RMSF 分析失败: {e}")
            result.update({'rmsf_mean': np.nan, 'rmsf_max': np.nan})

        # ══════════════════════════════════════════════════
        # 5. 回旋半径 Rg
        # ══════════════════════════════════════════════════
        rg_xvg = mol_dir / 'gyrate.xvg'
        rg_center_grp = 'Protein_LIG' if 'Protein_LIG' in ndx_content else 'Protein'
        try:
            self._run(
                ['gyrate', '-s', str(tpr), '-f', str(traj),
                 '-o', str(rg_xvg), '-n', str(ndx)],
                cwd=mol_dir, stdin=f'{rg_center_grp}\n', label='gyrate')
            rg_vals_nm = self._parse_xvg(rg_xvg)
            if rg_vals_nm:
                rg_vals = [v * 10.0 for v in rg_vals_nm]
                result['rg_mean'] = float(np.mean(rg_vals))
                result['rg_std']  = float(np.std(rg_vals))
        except Exception as e:
            log.warning(f"  Rg 分析失败: {e}")
            result.update({'rg_mean': np.nan, 'rg_std': np.nan})

        # ══════════════════════════════════════════════════
        # 6. 氢键（多级回退）
        # ══════════════════════════════════════════════════
        hbond_ok = False
        try:
            import MDAnalysis as mda
            from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
                HydrogenBondAnalysis as HBA)
            u = mda.Universe(str(tpr), str(traj))
            lig_sel        = f'resname {lig_resname}'
            pocket_sel_mda = f'protein and around {self.pocket_cutoff_angstrom} resname {lig_resname}'
            hbonds = HBA(
                universe=u, between=[[pocket_sel_mda, lig_sel]],
                d_a_cutoff=3.5, d_h_a_angle_cutoff=120, update_selections=True)
            hbonds.run(step=10)
            counts = hbonds.count_by_time()
            if counts is not None and len(counts) > 0:
                result['hbond_mean'] = float(np.mean(counts))
                result['hbond_max']  = float(np.max(counts))
                result['hbond_std']  = float(np.std(counts))
                hbond_ok = True
                log.info(f"  氢键 (MDAnalysis): "
                         f"{result['hbond_mean']:.2f} ± {result['hbond_std']:.2f} "
                         f"(max={result['hbond_max']:.0f})")
        except ImportError:
            log.warning("  MDAnalysis 未安装，回退 gmx hbond")
        except Exception as e_mda:
            log.warning(f"  MDAnalysis hbond 失败: {e_mda}")

        if not hbond_ok:
            hbond_xvg = mol_dir / 'hbond.xvg'
            try:
                self._run(
                    ['hbond', '-s', str(tpr), '-f', str(traj),
                     '-num', str(hbond_xvg), '-n', str(ndx)],
                    cwd=mol_dir, stdin=f'Protein\n{lig_resname}\n', label='hbond')
                hb_vals = self._parse_xvg(hbond_xvg)
                if hb_vals:
                    result['hbond_mean'] = float(np.mean(hb_vals))
                    result['hbond_max']  = float(np.max(hb_vals))
                    result['hbond_std']  = float(np.std(hb_vals))
                    hbond_ok = True
                    log.info(f"  氢键 (gmx hbond): {result['hbond_mean']:.2f}")
            except Exception:
                pass

        if not hbond_ok:
            result.update({'hbond_mean': np.nan, 'hbond_max': np.nan})

        # ══════════════════════════════════════════════════
        # ★ FIX-v5-6: 检查关键指标, 必要时 MDAnalysis 全兜底
        # ══════════════════════════════════════════════════
        critical_missing = (
            math.isnan(result.get('rmsd_mean', np.nan)) or
            math.isnan(result.get('com_distance_mean', np.nan))
        )
        if critical_missing:
            log.warning(f"  ⚠️  GROMACS 分析缺少关键指标, 启动 MDAnalysis 全兜底...")
            mda_fallback = self._analyze_trajectory_mdanalysis(
                mol_dir, lig_resname,
                pocket_cutoff=self.pocket_cutoff_angstrom)
            if mda_fallback is not None:
                # 用兜底结果填充缺失值
                for key, val in mda_fallback.items():
                    if key not in result or (isinstance(result.get(key), float)
                                              and math.isnan(result.get(key, np.nan))):
                        result[key] = val
                if mda_fallback.get('pocket_ok', False):
                    pocket_ok = True
                log.info(f"  ✅ MDAnalysis 兜底完成, 关键指标已填充")

        # ══════════════════════════════════════════════════
        # 7. 综合配体驻留评分
        # ══════════════════════════════════════════════════
        com_mean  = result.get('com_distance_mean', np.nan)
        rmsd_mean = result.get('rmsd_mean', np.nan)

        if pocket_ok:
            com_ceiling  = 8.0
            rmsd_ceiling = 5.0
        else:
            com_ceiling  = 20.0
            rmsd_ceiling = 5.0

        if not (math.isnan(com_mean) or math.isnan(rmsd_mean)):
            com_score  = max(0.0, min(1.0, 1.0 - com_mean / com_ceiling))
            rmsd_score = max(0.0, min(1.0, 1.0 - rmsd_mean / rmsd_ceiling))
            result['ligand_retention'] = round(0.6 * com_score + 0.4 * rmsd_score, 4)
            log.info(f"  配体驻留评分: {result['ligand_retention']:.3f} "
                     f"(COM={com_mean:.1f}Å [ceil={com_ceiling}], "
                     f"RMSD={rmsd_mean:.1f}Å [ceil={rmsd_ceiling}])")
        elif not math.isnan(rmsd_mean):
            result['ligand_retention'] = round(max(0.0, 1.0 - rmsd_mean / rmsd_ceiling), 4)
            log.info(f"  配体驻留评分 (仅RMSD): {result['ligand_retention']:.3f}")
        elif not math.isnan(com_mean):
            result['ligand_retention'] = round(max(0.0, 1.0 - com_mean / com_ceiling), 4)
            log.info(f"  配体驻留评分 (仅COM): {result['ligand_retention']:.3f}")
        else:
            result['ligand_retention'] = np.nan

        return result

    # ─── 主流水线 ────────────────────────────────────

    def run_md_pipeline(self, smiles, mol_id, pose_pdbqt=None):
        if not self._gmx_ok:
            return {'success': False, 'reason': 'gromacs_unavailable'}

        mol_dir = self.work_dir / mol_id
        mol_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"\n{'─'*55}")
        log.info(f"  MD 流水线开始: {mol_id}")
        log.info(f"{'─'*55}")

        try:
            log.info(f"  [1/8] 配体 GAFF2 拓扑 (acpype)")
            lig_dir  = mol_dir / 'lig'
            lig_info = self.prepare_ligand(smiles, mol_id, lig_dir)
            if lig_info is None:
                return {'success': False, 'reason': 'ligand_topology_failed'}

            lig_gro_lines = self._read_gro_coords(lig_info['gro'])
            lig_resname   = lig_gro_lines[0][5:10].strip() if lig_gro_lines else 'LIG'
            log.info(f"  配体残基名: {lig_resname}")
            lig_info_orig_gro = lig_info['gro']

            log.info(f"  [2/8] 蛋白拓扑 (pdb2gmx, {self.forcefield})")
            prot_gro, topol = self.prepare_protein(mol_dir)

            if pose_pdbqt and Path(pose_pdbqt).exists():
                log.info(f"  检测到对接姿态: {Path(pose_pdbqt).name}")
                docked_gro = lig_dir / f'{mol_id}_docked.gro'
                if self._convert_pdbqt_to_gro(
                        Path(pose_pdbqt), docked_gro, lig_resname,
                        ref_gro=lig_info_orig_gro, smiles=smiles,
                        prot_gro=prot_gro,
                        box_center=getattr(self, 'box_center', None)):
                    n_itp  = len(self._read_gro_coords(lig_info_orig_gro))
                    n_dock = len(self._read_gro_coords(docked_gro))
                    if n_itp == n_dock:
                        log.info(f"  ✅ 使用 Vina 对接姿态作为配体初始坐标 ({n_dock} 原子)")
                        lig_info['gro'] = docked_gro
                    else:
                        log.warning(f"  ⚠️  原子数不匹配: {n_dock} ≠ {n_itp}")
                        lig_info['gro'] = lig_info_orig_gro
                else:
                    log.warning(f"  ⚠️  PDBQT→GRO 失败，使用 acpype 构象")
                    lig_info['gro'] = lig_info_orig_gro
            else:
                log.warning(f"  ⚠️  未提供对接姿态，配体将使用随机3D构象！")

            log.info(f"  [3/8] 构建蛋白-配体复合物 GRO")
            complex_gro = self.build_complex(prot_gro, lig_info, mol_dir, topol)

            log.info(f"  [4/8] 溶剂化 + 加离子 (TIP3P, {self.ion_conc}M NaCl)")
            ions_gro = self.solvate_and_ionize(complex_gro, topol, mol_dir)

            log.info(f"  [5/8] 生成 index.ndx")
            ndx = self.make_index(ions_gro, mol_dir, lig_resname)

            log.info(f"  [6/8] 能量最小化 (EM)")
            em_mdp = mol_dir / 'em.mdp'
            em_tpr = mol_dir / 'em.tpr'
            self._write_mdp('em', em_mdp)
            self._grompp(em_mdp, ions_gro, topol, em_tpr, mol_dir, ndx=ndx, maxwarn=5)
            self._mdrun('em', mol_dir, timeout=86400)
            em_gro = mol_dir / 'em.gro'
            if not em_gro.exists():
                return {'success': False, 'reason': 'em_failed'}
            log.info(f"  ✅ EM 完成")

            log.info(f"  [7/8-a] NVT 平衡 (100 ps, 300K)")
            nvt_mdp = mol_dir / 'nvt.mdp'
            nvt_tpr = mol_dir / 'nvt.tpr'
            self._write_mdp_with_tcgrp_fallback('nvt', nvt_mdp, ndx)
            self._grompp(nvt_mdp, em_gro, topol, nvt_tpr, mol_dir,
                         ndx=ndx, ref_gro=em_gro, maxwarn=5)
            self._mdrun('nvt', mol_dir, timeout=14400)
            nvt_gro = mol_dir / 'nvt.gro'
            nvt_cpt = mol_dir / 'nvt.cpt'
            if not nvt_gro.exists():
                return {'success': False, 'reason': 'nvt_failed'}
            log.info(f"  ✅ NVT 完成")

            log.info(f"  [7/8-b] NPT 平衡 (100 ps, 1 bar)")
            npt_mdp = mol_dir / 'npt.mdp'
            npt_tpr = mol_dir / 'npt.tpr'
            self._write_mdp_with_tcgrp_fallback('npt', npt_mdp, ndx)
            self._grompp(npt_mdp, nvt_gro, topol, npt_tpr, mol_dir,
                         ndx=ndx, ref_gro=nvt_gro, cpt=nvt_cpt, maxwarn=5)
            self._mdrun('npt', mol_dir, timeout=14400)
            npt_gro = mol_dir / 'npt.gro'
            npt_cpt = mol_dir / 'npt.cpt'
            if not npt_gro.exists():
                return {'success': False, 'reason': 'npt_failed'}
            log.info(f"  ✅ NPT 完成")

            log.info(f"  [8/8] 生产 MD (GPU:{self.gpu_id}, {self.md_total_time}ns)")
            md_mdp = mol_dir / 'md.mdp'
            md_tpr = mol_dir / 'md.tpr'
            md_content = self._get_md_mdp(total_time_ns=self.md_total_time)
            ndx_content = ndx.read_text() if ndx.exists() else ''
            if 'Protein_LIG' not in ndx_content or 'Water_and_ions' not in ndx_content:
                md_content = md_content.replace(
                    'tc-grps                  = Protein_LIG  Water_and_ions',
                    'tc-grps                  = non-Water    Water')
            md_mdp.write_text(md_content)
            self._grompp(md_mdp, npt_gro, topol, md_tpr, mol_dir,
                         ndx=ndx, cpt=npt_cpt, maxwarn=5)
            self._mdrun('md', mol_dir, timeout=432000)
            md_xtc = mol_dir / 'md.xtc'
            if not md_xtc.exists():
                return {'success': False, 'reason': 'md_production_failed'}
            log.info(f"  ✅ 生产 MD 完成")

            log.info(f"  分析轨迹...")
            analysis = self.analyze_trajectory(mol_dir, lig_resname)

            if analysis is None:
                log.warning(f"  ❌ {mol_id} MD 稳定性熔断 (早期 RMSD 过高)")
                return {'success': False, 'reason': 'rmsd_cutoff'}

            if getattr(self, '_mmpbsa_calc', None) is not None:
                log.info(f"  [后处理] MM-PBSA 结合自由能计算")
                mmpbsa_result = self._mmpbsa_calc.run(mol_dir, lig_resname)
                analysis.update(mmpbsa_result)

            analysis['success']           = True
            analysis['mol_id']            = mol_id
            analysis['lig_resname']       = lig_resname
            analysis['used_docking_pose'] = (pose_pdbqt is not None and
                                             Path(pose_pdbqt).exists())
            log.info(
                f"  ✅ {mol_id} 完成 | "
                f"配体RMSD={analysis.get('rmsd_mean', float('nan')):.2f} Å | "
                f"COM={analysis.get('com_distance_mean', float('nan')):.2f} Å | "
                f"PocketRMSD={analysis.get('pocket_rmsd_mean', float('nan')):.2f} Å | "
                f"Retention={analysis.get('ligand_retention', float('nan')):.3f} | "
                f"HBond={analysis.get('hbond_mean', float('nan')):.1f}")
            return analysis

        except subprocess.TimeoutExpired as e:
            log.error(f"  ❌ {mol_id} 超时: {e}")
            return {'success': False, 'reason': f'timeout: {e}'}
        except RuntimeError as e:
            log.error(f"  ❌ {mol_id} 失败:\n{str(e)[:600]}")
            return {'success': False, 'reason': str(e)[:400]}
        except Exception as e:
            import traceback
            log.error(f"  ❌ {mol_id} 意外错误: {traceback.format_exc()[-600:]}")
            return {'success': False, 'reason': f'unexpected: {str(e)[:200]}'}

    # ─── 批量入口 ────────────────────────────────────

    def run_batch(self, df, smiles_col='smiles', max_mols=15):
        if not self._gmx_ok:
            log.warning("GROMACS 不可用，跳过 MD")
            for col in ['md_success', 'rmsd_mean', 'rmsd_std', 'rmsd_max',
                        'pocket_rmsd_mean', 'pocket_rmsd_std',
                        'com_distance_mean', 'com_distance_std',
                        'com_distance_final', 'ligand_retention',
                        'rmsf_mean', 'hbond_mean', 'rg_mean', 'lig_resname',
                        'backbone_rmsd_mean']:
                df[col] = np.nan
            return df

        subset = df.head(max_mols).copy()
        log.info(f"\n[MD] 批量 GROMACS MD: {len(subset)} 个分子")
        records = []
        for i, row in subset.iterrows():
            mol_id = f"mol_{i:05d}"
            raw_pose = row.get('vina_pose_pdbqt', None)
            if raw_pose is None or isinstance(raw_pose, float):
                pose_pdbqt = None
            else:
                pose_pdbqt = str(raw_pose)
                if not Path(pose_pdbqt).exists():
                    pose_pdbqt = None
            res = self.run_md_pipeline(row[smiles_col], mol_id, pose_pdbqt)
            res['smiles'] = row[smiles_col]
            records.append(res)

        md_df = pd.DataFrame(records)
        md_df['md_success'] = md_df.get('success', False)
        merge_cols = [
            'smiles', 'md_success',
            'rmsd_mean', 'rmsd_std', 'rmsd_max',
            'pocket_rmsd_mean', 'pocket_rmsd_std',
            'backbone_rmsd_mean', 'backbone_rmsd_std',
            'com_distance_mean', 'com_distance_std',
            'com_distance_final', 'com_distance_min',
            'ligand_retention',
            'rmsf_mean', 'rg_mean', 'rg_std',
            'hbond_mean', 'hbond_max', 'lig_resname',
        ]
        merge_cols = [c for c in merge_cols if c in md_df.columns]
        df = df.merge(md_df[merge_cols], on='smiles', how='left')
        ok = int(md_df.get('md_success', pd.Series(dtype=bool)).sum())
        log.info(f"[MD] 完成: {ok}/{len(subset)} 成功")
        return df


# ============================================================================
# Part 5: 综合评分排名 v5
# ============================================================================

class ComprehensiveScorer:
    """多维度综合评分 v5"""

    DEFAULT_WEIGHTS = {
        'admet_score':       0.10,
        'vina_score_norm':   0.20,
        'gnina_score_norm':  0.00,
        'ligand_retention':  0.20,
        'pocket_rmsd_score': 0.15,
        'md_stability':      0.00,
        'md_hbond':          0.05,
        'mmpbsa_norm':       0.40,
    }

    def __init__(self, weights=None):
        merged = dict(self.DEFAULT_WEIGHTS)
        if weights:
            merged.update(weights)
        total = sum(merged.values())
        self.weights = {k: v / total for k, v in merged.items()} if total > 0 else merged

    def _normalize_vina(self, scores):
        scores = scores.fillna(0)
        return ((-scores - 5) / 10).clip(0, 1)

    def _normalize_rmsd_ligand(self, rmsd):
        rmsd = rmsd.fillna(5.0)
        return (1 - (rmsd / 5.0)).clip(0, 1)

    def _normalize_pocket_rmsd(self, rmsd):
        rmsd = rmsd.fillna(3.0)
        return (1 - (rmsd / 3.0)).clip(0, 1)

    def _normalize_hbond(self, hbond):
        hbond = hbond.fillna(0)
        return (hbond / 5.0).clip(0, 1)

    def compute(self, df):
        df = df.copy()
        df['vina_score_norm']   = self._normalize_vina(
            df.get('vina_score', pd.Series([0]*len(df))))
        df['gnina_score_norm']  = df.get('gnina_cnn_score',
            pd.Series([np.nan]*len(df))).fillna(np.nan).clip(0, 1)
        df['md_stability']      = self._normalize_rmsd_ligand(
            df.get('rmsd_mean', pd.Series([np.nan]*len(df))))
        df['pocket_rmsd_score'] = self._normalize_pocket_rmsd(
            df.get('pocket_rmsd_mean', pd.Series([np.nan]*len(df))))
        df['md_hbond']          = self._normalize_hbond(
            df.get('hbond_mean', pd.Series([np.nan]*len(df))))
        df['mmpbsa_norm'] = (
            -df.get('mmpbsa_dg', pd.Series([np.nan]*len(df))).fillna(np.nan) / 50.0
        ).clip(0, 1)
        if 'ligand_retention' not in df.columns:
            df['ligand_retention'] = np.nan

        active_weights = dict(self.weights)
        if active_weights.get('vina_score_norm', 0) > 0.40:
            excess = active_weights['vina_score_norm'] - 0.40
            active_weights['vina_score_norm'] = 0.40
            for k in ['admet_score', 'ligand_retention']:
                if k in active_weights:
                    active_weights[k] += excess / 2

        if not df['gnina_score_norm'].notna().any():
            log.info("  评分: GNINA 维度无数据，权重归零")
            active_weights['gnina_score_norm'] = 0.0
        if not df.get('mmpbsa_norm', pd.Series([np.nan]*len(df))).notna().any():
            log.info("  评分: MM-PBSA 维度无数据，权重归零")
            active_weights['mmpbsa_norm'] = 0.0

        md_ok = df.get('md_success', pd.Series([False]*len(df))).any()
        if not md_ok:
            log.info("  评分: MD 维度无数据，权重归零")
            for k in ['ligand_retention', 'pocket_rmsd_score', 'md_stability', 'md_hbond']:
                active_weights[k] = 0.0

        total = sum(active_weights.values())
        if total > 0:
            active_weights = {k: v / total for k, v in active_weights.items()}

        log.info(f"  有效权重: { {k: f'{v:.3f}' for k, v in active_weights.items() if v > 0} }")

        composite = pd.Series(0.0, index=df.index)
        for col, weight in active_weights.items():
            if col in df.columns and weight > 0:
                composite += df[col].fillna(0) * weight

        df['composite_score'] = composite.astype(float).round(4)
        df = df.sort_values('composite_score', ascending=False).reset_index(drop=True)
        df['final_rank'] = range(1, len(df) + 1)
        return df

    def generate_report(self, df, top_n=20, output_dir=None):
        top = df.head(top_n).copy()
        report_cols = [
            'final_rank', 'smiles', 'composite_score', 'admet_score',
            'vina_score', 'ligand_retention',
            'com_distance_mean', 'com_distance_std', 'com_distance_final',
            'rmsd_mean', 'rmsd_std', 'pocket_rmsd_mean', 'pocket_rmsd_std',
            'hbond_mean', 'backbone_rmsd_mean', 'rg_mean',
            'mmpbsa_dg', 'mmpbsa_dg_std',
            'MW', 'LogP', 'TPSA', 'QED', 'Ro5_violations', 'PAINS', 'md_success',
        ]
        report_cols = [c for c in report_cols if c in top.columns]
        report = top[report_cols]

        log.info(f"\n{'=' * 70}")
        log.info(f"🏆 最终候选化合物 Top {len(report)}")
        log.info(f"{'=' * 70}")
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 200)
        pd.set_option('display.float_format', '{:.3f}'.format)
        print(report.to_string(index=False))

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            report.to_csv(output_dir / f'final_top{top_n}_candidates.csv', index=False)
            try:
                report.to_excel(output_dir / f'final_top{top_n}_candidates.xlsx', index=False)
            except Exception:
                pass
            log.info(f"  报告已保存: {output_dir}/final_top{top_n}_candidates.csv")
        return report


# ============================================================================
# Part 6: 完整管线主函数
# ============================================================================

def run_validation_pipeline(
    input_csv, receptor_pdbqt, receptor_pdb,
    box_center, box_size,
    output_dir='validation_results', run_name='NLRP3_Validation',
    smiles_col='smiles', admet_hard_filter=True, use_api=False,
    admetlab_key=None, vina_executable='vina', exhaustiveness=16,
    binding_cutoff=-8.5, gnina_executable='gnina', run_gnina=True,
    gmx_executable='gmx', acpype_executable='acpype',
    run_md=True, run_mmpbsa=True, mmpbsa_executable='gmx_MMPBSA',
    mmpbsa_startframe=1, mmpbsa_endframe=1000, mmpbsa_interval=10,
    md_top_n=15, n_threads=8, gpu_id=None,
    final_top_n=20, scorer_weights=None,
    box_distance=1.2, box_type='dodecahedron',
    center_protein=False,            # ★ FIX-v5-3: 新增参数
    pocket_cutoff_angstrom=10.0,     # ★ FIX-v5-4: 新增参数
):
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    _cfg_path = Path('validation_config.yaml')
    if not _cfg_path.exists():
        _cfg_path = Path('src/evaluation/validation_config.yaml')
    if _cfg_path.exists():
        with open(_cfg_path, 'r') as _f:
            _run_cfg = yaml.safe_load(_f)
    else:
        _run_cfg = {}

    output_dir = Path(output_dir) / f"{run_name}_{ts}"
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"\n{'=' * 70}")
    log.info(f"多层次计算验证管线启动 v5")
    log.info(f"  输出目录: {output_dir}")
    log.info(f"  center_protein: {center_protein}")
    log.info(f"  pocket_cutoff: {pocket_cutoff_angstrom} Å")
    log.info(f"{'=' * 70}")

    stats = {'run_name': f"{run_name}_{ts}"}

    df = pd.read_csv(input_csv)
    if smiles_col not in df.columns:
        raise ValueError(f"CSV 中找不到 SMILES 列: {smiles_col}")
    log.info(f"\n[输入] {len(df):,} 个候选分子")
    stats['input_count'] = len(df)

    # ── Stage 1: ADMET ──
    log.info("\n" + "─" * 60)
    log.info("[Stage 1/4] ADMET 评估")
    log.info("─" * 60)
    admet_calc = ADMETCalculator(swissadme_enabled=use_api, admetlab_key=admetlab_key)
    df = admet_calc.evaluate_batch(df[smiles_col].tolist(), use_api=use_api)
    if admet_hard_filter:
        df = admet_calc.filter_hard(df)
    df.to_csv(output_dir / 'stage1_admet.csv', index=False)
    stats['after_admet'] = len(df)
    log.info(f"  ✅ ADMET 后: {len(df):,} 个分子")

    # ── Stage 2: Vina ──
    log.info("\n" + "─" * 60)
    log.info("[Stage 2/4] AutoDock Vina 对接")
    log.info("─" * 60)
    vina = VinaDocking(
        receptor_pdbqt=receptor_pdbqt,
        box_center=box_center,
        box_size=box_size,
        receptor_pdb=receptor_pdb,
        vina_executable=vina_executable,
        exhaustiveness=exhaustiveness,
        work_dir=str(output_dir / 'vina_work'))
    df = vina.dock_batch(df, smiles_col=smiles_col, binding_cutoff=binding_cutoff)
    df = vina.filter_by_binding(df, cutoff=binding_cutoff)
    df.to_csv(output_dir / 'stage2_docking.csv', index=False)
    stats['after_docking'] = len(df)

    if run_gnina and len(df) > 0:
        log.info("\n" + "─" * 60)
        log.info("[Stage 2b] GNINA 交叉验证")
        log.info("─" * 60)
        gnina = GNINADocking(
            receptor_pdb=receptor_pdb, box_center=box_center, box_size=box_size,
            gnina_executable=gnina_executable,
            work_dir=str(output_dir / 'gnina_work'))
        df = gnina.rescore_batch(df)
        df.to_csv(output_dir / 'stage2b_gnina.csv', index=False)

    # ── Stage 3: MD ──
    if run_md and len(df) > 0:
        log.info("\n" + "─" * 60)
        log.info(f"[Stage 3/4] GROMACS MD (top {md_top_n})")
        log.info("─" * 60)
        gmx_sim = GMXMDSimulation(
            receptor_pdb=receptor_pdb,
            work_dir=str(output_dir / 'md_work'),
            gmx_executable=gmx_executable,
            acpype_executable=acpype_executable,
            n_threads=n_threads, gpu_id=gpu_id,
            box_distance=box_distance, box_type=box_type,
            center_protein=center_protein)  # ★ FIX-v5-3
        gmx_sim.md_total_time = _run_cfg.get('md_total_time', 100)
        # ★ FIX-v5-4: 设置口袋截断
        gmx_sim.pocket_cutoff_angstrom = pocket_cutoff_angstrom
        stab_cfg = _run_cfg.get('md_stability_check', {})
        gmx_sim.stability_check_enabled = stab_cfg.get('enabled', True)
        gmx_sim.stability_threshold     = stab_cfg.get('threshold_rmsd', 5.0)
        gmx_sim.stability_frame_limit   = stab_cfg.get('frame_limit', 20)

        if run_mmpbsa:
            gmx_sim._mmpbsa_calc = MMPBSACalculator(
                gmx_executable=gmx_executable,
                mmpbsa_executable=mmpbsa_executable,
                startframe=mmpbsa_startframe,
                endframe=mmpbsa_endframe,
                interval=mmpbsa_interval,
                n_threads=n_threads)

        gmx_sim.box_center = list(box_center)
        df = gmx_sim.run_batch(df, smiles_col=smiles_col, max_mols=md_top_n)
        df.to_csv(output_dir / 'stage3_md.csv', index=False)
        stats['md_success'] = int(df.get('md_success', pd.Series([False]*len(df))).sum())

    # ── Stage 4: 综合评分 ──
    log.info("\n" + "─" * 60)
    log.info("[Stage 4/4] 综合评分排名")
    log.info("─" * 60)
    scorer = ComprehensiveScorer(weights=scorer_weights)
    df     = scorer.compute(df)
    report = scorer.generate_report(df, top_n=final_top_n, output_dir=output_dir)

    df.to_csv(output_dir / 'all_candidates_scored.csv', index=False)
    stats['final_count']   = len(report)
    stats['top_vina']      = float(df['vina_score'].min()) if 'vina_score' in df.columns else None
    stats['top_composite'] = float(df['composite_score'].max()) if 'composite_score' in df.columns else None
    with open(output_dir / 'stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    try:
        from validation_report import generate_all_reports
        log.info("\n[Report] 生成可视化报告...")
        md_work = output_dir / 'md_work' if run_md else None
        generate_all_reports(df=df, stats=stats, output_dir=output_dir,
                             md_work_dir=md_work, top_n=final_top_n)
    except ImportError:
        log.info("  ⚠️  validation_report.py 未找到，跳过可视化")
    except Exception as e:
        log.warning(f"  ⚠️  报告生成失败: {e}")

    log.info(f"\n{'=' * 70}")
    log.info("✅ 验证管线完成")
    log.info(f"   最终候选: {len(report)} 个")
    log.info(f"   结果目录: {output_dir}")
    log.info(f"{'=' * 70}")

    return report, stats


# ============================================================================
# Part 7: 命令行入口
# ============================================================================

def build_default_config():
    return {
        'input_csv':        'screening_results/final_top500_hits.csv',
        'receptor_pdbqt':   'receptor/NLRP3_NACHT.pdbqt',
        'receptor_pdb':     'receptor/NLRP3_NACHT.pdb',
        'output_dir':       'validation_results',
        'run_name':         'NLRP3_Validation',
        'smiles_col':       'smiles',
        'box_center':       [15.2, 22.8, -8.4],
        'box_size':         [25.0, 25.0, 25.0],
        'admet_hard_filter': True,
        'use_api':           False,
        'admetlab_key':      None,
        'vina_executable':  'vina',
        'exhaustiveness':   16,
        'binding_cutoff':   -8.5,
        'gnina_executable': 'gnina',
        'run_gnina':        False,
        'gmx_executable':   'gmx',
        'acpype_executable': 'acpype',
        'run_md':           True,
        'run_mmpbsa':       False,
        'mmpbsa_executable': 'gmx_MMPBSA',
        'mmpbsa_startframe': 20,
        'mmpbsa_endframe':   100,
        'mmpbsa_interval':   1,
        'md_top_n':         15,
        'n_threads':        8,
        'gpu_id':           None,
        'final_top_n':      20,
        'box_distance':     1.2,
        'box_type':         'dodecahedron',
        'center_protein':   False,          # ★ v5 新增
        'pocket_cutoff_angstrom': 10.0,     # ★ v5 新增
        'scorer_weights': {
            'admet_score':       0.10,
            'vina_score_norm':   0.20,
            'ligand_retention':  0.20,
            'pocket_rmsd_score': 0.15,
            'md_hbond':          0.05,
            'mmpbsa_norm':       0.40,
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description='多层次计算验证管线 v5 (ADMET→Vina→GNINA→GROMACS MD)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config',     '-c', default='validation_config.yaml')
    parser.add_argument('--input',      '-i', default=None)
    parser.add_argument('--output',     '-o', default=None)
    parser.add_argument('--no_md',      action='store_true')
    parser.add_argument('--no_gnina',   action='store_true')
    parser.add_argument('--use_api',    action='store_true')
    parser.add_argument('--gen_config', action='store_true')
    args = parser.parse_args()

    if args.gen_config:
        cfg = build_default_config()
        cfg_path = Path(args.config)
        with open(cfg_path, 'w', encoding='utf-8') as f:
            yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        log.info(f"默认配置文件已生成: {cfg_path}")
        return

    cfg_path = Path(args.config)
    if cfg_path.exists():
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
    else:
        log.warning(f"配置文件 {cfg_path} 不存在，使用内置默认值")
        cfg = build_default_config()

    if args.input:    cfg['input_csv']  = args.input
    if args.output:   cfg['output_dir'] = args.output
    if args.no_md:    cfg['run_md']     = False
    if args.no_gnina: cfg['run_gnina']  = False
    if args.use_api:  cfg['use_api']    = True

    run_validation_pipeline(
        input_csv        = cfg['input_csv'],
        receptor_pdbqt   = cfg['receptor_pdbqt'],
        receptor_pdb     = cfg['receptor_pdb'],
        box_center       = tuple(cfg['box_center']),
        box_size         = tuple(cfg['box_size']),
        output_dir       = cfg.get('output_dir', 'validation_results'),
        run_name         = cfg.get('run_name', 'NLRP3_Validation'),
        smiles_col       = cfg.get('smiles_col', 'smiles'),
        admet_hard_filter= cfg.get('admet_hard_filter', True),
        use_api          = cfg.get('use_api', False),
        admetlab_key     = cfg.get('admetlab_key'),
        vina_executable  = cfg.get('vina_executable', 'vina'),
        exhaustiveness   = cfg.get('exhaustiveness', 16),
        binding_cutoff   = cfg.get('binding_cutoff', -8.5),
        gnina_executable = cfg.get('gnina_executable', 'gnina'),
        run_gnina        = cfg.get('run_gnina', False),
        gmx_executable   = cfg.get('gmx_executable', 'gmx'),
        acpype_executable= cfg.get('acpype_executable', 'acpype'),
        run_md           = cfg.get('run_md', True),
        run_mmpbsa       = cfg.get('run_mmpbsa', False),
        mmpbsa_executable= cfg.get('mmpbsa_executable', 'gmx_MMPBSA'),
        mmpbsa_startframe= cfg.get('mmpbsa_startframe', 20),
        mmpbsa_endframe  = cfg.get('mmpbsa_endframe', 100),
        mmpbsa_interval  = cfg.get('mmpbsa_interval', 1),
        md_top_n         = cfg.get('md_top_n', 15),
        n_threads        = cfg.get('n_threads', 8),
        gpu_id           = cfg.get('gpu_id'),
        final_top_n      = cfg.get('final_top_n', 20),
        scorer_weights   = cfg.get('scorer_weights'),
        box_distance     = cfg.get('box_distance', 1.2),
        box_type         = cfg.get('box_type', 'dodecahedron'),
        center_protein   = cfg.get('center_protein', False),           # ★ v5
        pocket_cutoff_angstrom = cfg.get('pocket_cutoff_angstrom', 10.0),  # ★ v5
    )


if __name__ == '__main__':
    main()