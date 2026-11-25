from pymol import cmd
import argparse
import numpy as np
from Bio import PDB
from Bio.PDB import MMCIFParser, NeighborSearch

atom_radii = {
    "H": 1.20, 
    "C": 1.70, 
    "N": 1.55, 
    "O": 1.52,
    "S": 1.80,
    "F": 1.47, 
    "P": 1.80, 
    "CL": 1.75, 
    "MG": 1.73,
}

def VdW_check(file, clash_cutoff = 1):
    parser = MMCIFParser() 
    structure = parser.get_structure('label_protein',file)
    chains = list(structure.get_chains())
    clash_count = {}
    clash_atoms = []

    for chain in chains: 
        residues = list(chain.get_residues()) 
        atoms = [a for res in residues for a in res.get_atoms()]
        search = NeighborSearch(atoms)
        nearby_atom = search.search_all(2.2, level='A') #Limited as it might miss some atoms
        for a1, a2 in nearby_atom: 
            a1_radius = atom_radii.get(str(a1.element))
            a2_radius = atom_radii.get(str(a2.element))
            ideal_dist = a1_radius + a2_radius 
            dist = a1-a2 #Real distance
            if dist < clash_cutoff*ideal_dist:
                clash_count[f'{a1.id}_{a1.get_parent().id[1]}_{chain.id}-{a2.id}_{a2.get_parent().id[1]}_{chain.id}'] = (dist, clash_cutoff*ideal_dist)
                clash_atoms.append((a1, a2, dist))
            else: 
                continue

    return clash_count, clash_atoms

def pymol_visualization(file, clash_cutoff: float=0.4):
    cmd.load(file, 'struc')
    cmd.show('cartoon','struc')
    model = cmd.get_model('struc')
    atoms = model.atom #With properties: name, resi, chain, symbol (aka element), id, and coord. An itterable object
    bonds = model.bond #The bond, each holding a pair of positions in model.atom
    bonded_atoms = [(atoms[bond.index[0]], atoms[bond.index[1]]) for bond in bonds]
    bonds_index_full = [pair for (k,q) in (b.index for b in bonds) for pair in [(k,q), (q,k)]] #The original code only goes forward causing some atoms to never be the starting atom. Reversing the thing fix this problem.
    for bond in bonds_index_full: 
        i, j = bond
        index = [(k,q) for (k, q) in bonds_index_full if q!=i and k == j]
        for k,q in index:
            pair = (atoms[i], atoms[q])
            bonded_atoms.append(pair)
            index_2 = [c for (b, c) in bonds_index_full if b==q and c!=k]
            for c in index_2: 
                pair_2 = (atoms[i], atoms[c])
                bonded_atoms.append(pair_2)

    pairs = cmd.find_pairs('struc', 'struc', cutoff=4) #Similar to NeighborSearch. Note: Each pair is repeated twice (a,b) and (b,a)
    clash_count = {}
    k = 0 
    for (obj1, a1), (obj2, a2) in pairs:
        if a1 > a2:
            continue

        a1 = atoms[a1-1]
        a2 = atoms[a2-1]
        if (a1,a2) in bonded_atoms: 
            continue 
        else:
            cmd.select('a1', f'struc and id {a1.id}') #a1 = name of selection, 2nd slot: the command. struc = name of structure and id (= serial number. The order that atoms appear in the structure)
            cmd.select('a2', f'struc and id {a2.id}')
            ideal_vdw_dist = atom_radii.get(str(a1.symbol.upper())) + atom_radii.get(str(a2.symbol.upper()))
            if cmd.distance(f'clash_{k}', 'a1', 'a2') < ideal_vdw_dist - clash_cutoff:
                clash_count[f'{a1.name}_{a1.resi}_{a1.chain}-{a2.name}_{a2.resi}_{a2.chain}'] = cmd.distance(f'clash_{k}', 'a1', 'a2') 
                k +=1
            else:
                pass

    return clash_count

if __name__ == '__main__': 
    parser = argparse.ArgumentParser()
    parser.add_argument('--structure')
    arg = parser.parse_args() #Read what input from parser has been filled
    structure = arg.structure #extract it here 
    #clash_count, _ = VdW_check(structure)
    #if clash_count.items is None: 
        #print('No clash found')
    #else:
        #for k, d in clash_count.items(): 
            #measured_distance, cut_off_distance = d 
            #print(f"Clash found at: {k}. With measured distance: {measured_distance}. Cut-off distance: {cut_off_distance}")
        
    print(pymol_visualization(structure))