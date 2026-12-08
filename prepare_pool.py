"""Convert a {code: SMILES} JSON file into the .pth pool that NCFlow's design code reads.

Adapted from ncflow/preprocessing/process_ncaa_pool_for_design.py.

Usage:
    python prepare_pool.py                         # cys_pool.json -> data/ncaa/cys_pool.pth
    python prepare_pool.py my_pool.json out.pth
"""
import json
import sys
from pathlib import Path

# Use NCFlow's own code and the Boltz copy that matches it
NCFLOW = Path(__file__).parent / "ncflow_pipeline"
sys.path[:0] = [str(NCFLOW / "libs"), str(NCFLOW / "ncflow")]

import numpy as np
import torch
from rdkit import Chem
from utils.constants import three_to_one_letter
from utils.rdkit_utils import (
    construct_biotite,
    get_bond_list,
    get_bond_list_kek,
    get_bond_matrix,
    reorder_mol,
)

HERE = Path(__file__).parent


def convert(pool):
    out = {}
    for code, smiles in pool.items():
        mol = Chem.MolFromSmiles(smiles)
        mol = reorder_mol(mol, use_fmoc=False) if mol is not None else None
        if not mol:
            print(f"SKIPPED {code}: could not read SMILES {smiles}")
            continue
        mol = Chem.RWMol(mol)
        mol.RemoveAtom(4)  # remove the acid's OH: in a peptide it belongs to the next residue

        atom_types = [atom.GetSymbol().upper() for atom in mol.GetAtoms()]
        bond_matrix = get_bond_matrix(mol)
        if torch.any(bond_matrix.sum(-1) == 0).item():
            print(f"SKIPPED {code}: has an unconnected atom")
            continue

        smiles_new = Chem.MolToSmiles(mol)
        if "." in smiles_new:
            print(f"SKIPPED {code}: more than one fragment after editing")
            continue

        biotite_array = construct_biotite(atom_types, np.array(get_bond_list_kek(mol)))
        
        entry = {
            "id": code,
            "smiles": smiles_new,
            "biotite": biotite_array,
            "atom_types": atom_types,
            "bond_matrix": bond_matrix,
        }
        # NCFlow looks candidates up by the residue being replaced, so store under every natural residue
        for parent in three_to_one_letter.keys():
            out.setdefault(parent, []).append(entry)
        print(f"OK {code}: {len(atom_types)} atoms, first four names {list(biotite_array.atom_name[:4])}")
    return out


if __name__ == "__main__":
    pool_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cys_pool.json"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "data" / "ncaa" / "cys_pool.pth"

    pool = json.loads(pool_path.read_text())
    result = convert(pool)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, out_path)
    print(f"Saved {len(pool)} candidates under {len(result)} residue names -> {out_path}")
