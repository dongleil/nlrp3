#!/usr/bin/env python3
"""
patch_acpype.py
一键修复 validation_pipeline.py 中 acpype 路径问题
"""
import re, shutil
from pathlib import Path

TARGET = Path('/home/dll/NLRP3_2/src/evaluation/validation_pipeline.py')
BACKUP = TARGET.with_suffix('.py.bak_acpype')

shutil.copy2(TARGET, BACKUP)
print(f"备份已保存: {BACKUP}")

content = TARGET.read_text()

# ── 插入 _find_acpype 静态方法（在 prepare_ligand 之前）──
FIND_ACPYPE = '''
    @staticmethod
    def _find_acpype() -> str:
        """自动查找 acpype，兼容 conda 环境未激活的情况"""
        import shutil as _shutil, sys, os
        p = _shutil.which('acpype')
        if p:
            return p
        py_bin = Path(sys.executable).parent
        for name in ['acpype', 'acpype.py']:
            c = py_bin / name
            if c.exists():
                return str(c)
        hardcoded = [
            '/home/dll/miniconda3/envs/nlrp3/bin/acpype',
            '/opt/conda/envs/nlrp3/bin/acpype',
            '/usr/local/bin/acpype',
        ]
        for c in hardcoded:
            if Path(c).exists():
                return c
        return 'acpype'

'''

# 在 prepare_ligand 定义之前插入
content = content.replace(
    '    def prepare_ligand(',
    FIND_ACPYPE + '    def prepare_ligand('
)

# ── 替换 acpype 调用块 ──
OLD = """        try:
            result = subprocess.run(
                ['acpype', '-i', str(sdf), '-n', str(charge),
                 '-a', 'gaff2', '-o', 'gmx', '-b', mol_id],
                cwd=str(lig_dir), capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                log.error(f"  [{mol_id}] acpype 失败:\\n{result.stderr[-500:]}")
                return None
        except subprocess.TimeoutExpired:
            log.error(f"  [{mol_id}] acpype 超时")
            return None"""

NEW = """        acpype_bin = self._find_acpype()
        log.info(f"  [{mol_id}] acpype 路径: {acpype_bin}")
        result = None
        for charge_method in [None, 'gas']:
            cmd = [acpype_bin, '-i', str(sdf), '-n', str(charge),
                   '-a', 'gaff2', '-o', 'gmx', '-b', mol_id]
            if charge_method:
                cmd += ['-c', charge_method]
            try:
                result = subprocess.run(
                    cmd, cwd=str(lig_dir),
                    capture_output=True, text=True, timeout=600)
            except FileNotFoundError:
                log.error(f"  [{mol_id}] acpype 未找到: {acpype_bin}\\n"
                          f"  请确认 conda activate nlrp3 后 which acpype")
                return None
            except subprocess.TimeoutExpired:
                log.error(f"  [{mol_id}] acpype 超时 (600s)")
                return None
            if result.returncode == 0:
                log.info(f"  [{mol_id}] acpype 成功"
                         + (f" (charge={charge_method})" if charge_method else ""))
                break
            log.warning(f"  [{mol_id}] acpype 失败 (charge_method={charge_method})\\n"
                        f"  STDOUT: {result.stdout[-600:]}\\n"
                        f"  STDERR: {result.stderr[-600:]}")
        if result is None or result.returncode != 0:
            log.error(f"  [{mol_id}] acpype 全部方法均失败，请手动测试:")
            log.error(f"    cd {lig_dir} && {acpype_bin} -i {sdf.name} "
                      f"-n {charge} -a gaff2 -o gmx -b {mol_id}")
            return None"""

if OLD in content:
    content = content.replace(OLD, NEW)
    print("✅ acpype 调用块替换成功")
else:
    print("❌ 未找到 acpype 调用块，请手动检查缩进是否一致")

TARGET.write_text(content)
print(f"✅ 修复已写入: {TARGET}")