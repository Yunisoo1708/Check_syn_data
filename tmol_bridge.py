"""Use tmol (Python 3.12 environment) from the pymol-oss environment (Python 3.11, has PyRosetta).
Two environments cannot be imported into one Python process, so fast_relax_tmol here:
  1. starts the tmol Python as a separate process (tmol_run.py), which calls fast_relax_tmol from tmol_worker.py (your function: relaxes and saves a CIF, returns its path),
  2. reads that CIF back with PyRosetta and returns a PyRosetta Pose.
It has the same name and arguments as fast_relax_tmol in tmol_worker.py, so in Rosetta_scoring.py only the import line changes:
    from tmol_bridge import fast_relax_tmol
Every call costs about 7 s of start-up (Python + torch + tmol) on top of the relax itself."""
import json, subprocess, tempfile
from pathlib import Path
import biotite.structure.io as bsio
import pyrosetta

TMOL_PYTHON = '/home/yunisoo/binder/envs/tmol/bin/python'
RUNNER = Path(__file__).parent / 'tmol_run.py'


def fast_relax_tmol(file, chain_id=None, resnum=None, radius: float = 8.0, prepare_ligands: bool = True):
    with tempfile.TemporaryDirectory() as tmp:                  # a private folder for the messages of this call
        args, result = Path(tmp) / 'args.json', Path(tmp) / 'result.json'
        args.write_text(json.dumps({'file': str(file), 'chain_id': chain_id, 'resnum': resnum,
                                    'radius': radius, 'prepare_ligands': prepare_ligands}))
        proc = subprocess.run([TMOL_PYTHON, str(RUNNER), str(args), str(result)], capture_output=True, text=True, cwd=str(RUNNER.parent))
        if proc.returncode != 0 or not result.exists():         # show the real error from the tmol side
            raise RuntimeError(f'tmol relax failed for {file} (exit {proc.returncode}):\n{proc.stderr[-2000:]}')
        cif_path = json.loads(result.read_text())['path']       # the CIF that your function saved
        structure = bsio.load_structure(cif_path, model=1)
        structure = structure[structure.element != 'H'] #Remove H from the structure to avoid errors with disulfide recognition with Pyrosetta
        clean = Path(cif_path).with_name(Path(cif_path).stem + '_no_HOH.cif' ) #With_name only works with path object
        bsio.save_structure(str(clean), structure)
    return pyrosetta.pose_from_file(str(clean))                   # PyRosetta reads it, back in this environment
