"""List chains and residue names in a PDB/CIF file, and find interface residues.

Usage:
    python list_residues.py 1APM_tu.cif
    python list_residues.py 1APM_tu.cif --peptide P --cutoff 5.0
"""
import argparse
from pathlib import Path

from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
from Bio.PDB.Polypeptide import is_aa


def load_model(path):
    parser = MMCIFParser(QUIET=True) if Path(path).suffix == ".cif" else PDBParser(QUIET=True) #Suffix = anything that ends with ".something" inclduing ".cif"
    structure = parser.get_structure("x", path)
    return structure[0]                       # first (usually only) model


def describe(residue):
    hetflag, number, icode = residue.id       # Biopython's residue ID is a 3-part tuple
    return {
        "chain": residue.get_parent().id,
        "number": number,
        "name": residue.get_resname(),        # e.g. 'ALA', or a custom ncAA code
        "standard": bool(is_aa(residue, standard=True)),
        "hetero": hetflag.strip() != "",      # ligands, waters, modified residues
    }


def interface_residues(model, peptide_id, cutoff):
    """Residues of the peptide chain with any atom within `cutoff` Å of another chain."""
    others = [a for c in model if c.id != peptide_id for a in c.get_atoms()]
    ns = NeighborSearch(others)
    found = []
    for res in model[peptide_id]:
        if any(ns.search(atom.coord, cutoff) for atom in res):
            found.append(res)
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--peptide", default=None, help="chain ID of the peptide")
    ap.add_argument("--cutoff", type=float, default=5.0)
    args = ap.parse_args()

    model = load_model(args.file)

    print("Chains and residues")
    for chain in model:
        info = [describe(r) for r in chain]
        names = " ".join(i["name"] for i in info)
        print(f"  {chain.id:>4} ({len(info)} residues): {names}")
        odd = [f'{i["name"]}{i["number"]}' for i in info if not i["standard"]]
        if odd:
            print(f"       non-standard: {odd}")

    if args.peptide:
        print(f"\nResidues of chain {args.peptide} within {args.cutoff} Å of other chains")
        for res in interface_residues(model, args.peptide, args.cutoff):
            d = describe(res)
            print(f"  {d['chain']} {d['number']:>4} {d['name']}")
