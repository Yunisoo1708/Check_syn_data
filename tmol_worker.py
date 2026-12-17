import json, sys, time, traceback
from pathlib import Path
import torch
import numpy as np #!Claude wrote this: needed for np.isin in the atom-name fix below
import biotite.structure.info as info #!Claude wrote this: info.residue('ALA').atom_name gives the real (standard) atom names of a residue
from tmol import atom_array_from_file, pose_stack_from_atom_array, beta2016_score_function, file_from_pose_stack
from tmol import fast_relax, CartesianMoveMap, CartesianRelaxMinimizer #Fast_relax in tmol is a function.
from tmol.ops import select_blocks_from_pose_stack, compute_block_centroids_and_furthest_dist, compute_block_adjacency, res_mask_to_coord_mask, build_sidechain_coord_mask
from tmol.pack import create_dunbrack_sampler_from_database, FixedAAChiSampler, IncludeCurrentSampler   


#!Claude wrote this: the 20 standard amino acids. Only these get the atom-name fix below (NCAAs such as CSO keep their atoms because prepare_ligands=True reads them as they are).
CANONICAL = {'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
             'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PATH = Path(__file__).parent/'tmol_relaxed_structures'
PATH.mkdir(parents=True, exist_ok=True)
    

def fast_relax_tmol(file: str, chain_id=None, resnum=None, radius: float = 8.0, prepare_ligands: bool=True): #Prepare ligands (True) = Tell tmols to prepare the parameters for ncaa residues 
    atoms = atom_array_from_file(file) #Print out a subclass of biotite object. This is purely atoms

    #!Claude wrote this block (atom-name fix for canonical substitutions)
    #PROBLEM: NCFlow's pool (cys_pool.pth) names every side-chain atom generically (C4, C5, N6, ...), so a mutant ALA has atoms N, CA, C, O, C4 and no CB.
    #         PyRosetta silently ignored the unknown name. tmol refuses it: "Heavy atoms are absent from the selected chemical definitions: ALA ... C4".
    #WHY THIS FIXES IT: we delete the side-chain atoms of the mutated residue whose names are not real names for that residue. tmol then rebuilds the side chain itself
    #         (checked on ALA, PHE and ASN) with correct names (CB, CG, ...), and the relax below repacks it anyway.
    #         The control residue already has real names, so nothing is deleted and its native side chain stays untouched.
    if resnum is not None:
        in_res = (atoms.chain_id == chain_id) & (atoms.res_id == int(resnum)) #True for every atom of the mutated residue
        name = atoms.res_name[in_res][0] #Three-letter name of the mutated residue
        if name in CANONICAL: #NCAAs are skipped on purpose (see CANONICAL above)
            valid = list(info.residue(name).atom_name) #Real atom names for this residue, e.g. ALA -> N, CA, C, O, CB (+ H)
            atoms = atoms[~(in_res & ~np.isin(atoms.atom_name, valid))] #Keep everything except atoms that are in the mutated residue AND not in the valid list
    pose, context = pose_stack_from_atom_array(atoms, DEVICE, prepare_ligands=prepare_ligands, return_context=True) #Picture Pose lick a list of block, which includes multiple poses in there. This case there is only one pose.
    sfxn = beta2016_score_function(DEVICE, param_db=context.parameter_database) #When a structure introduces ligand residue types at load time, the score function must be created from the ligand-extended parameter database
    scorer = sfxn.render_whole_pose_scoring_module(pose) # render_whole_pose_scoring_module = Method of beta2016 (Use only when you need to score something independently for yourself)

    #task = PackerTask(pose, PackerPalette()) #Think of it like an instruction sheet that controls what is allowed to change rotamers and what is not. PackerPalette is the list of which residue types are allowed at each position

    if resnum is not None: 
        selected_residue = select_blocks_from_pose_stack(pose, f'[0, {chain_id}, {resnum}]')  #Have shape (n_poses, n_blocks). THis is also a true/false matrix. NOTE: blocks = Residue
        centroids, radious = compute_block_centroids_and_furthest_dist(pose) #Return # centroids: (n_poses, n_blocks, 3) one xyz per residue (Average position of all atoms in that residue).  radii: (n_poses, n_blocks) (One radius per residue - the furthest distance from centroid to the furthest atom in the same residue)
        adjacency = compute_block_adjacency(centroids, radious, constant=radius) #Return a yes/no boolean matrix (shape: (n_poses, n_blocks, n_blocks) ).
        broad_cast_selected_residue = selected_residue.unsqueeze(-1) #(n_poses, n_blocks) -> (n_poses, n_blocks, n_blocks)
        site = (adjacency & broad_cast_selected_residue).any(dim=1) | selected_residue #Dim = 1 is used to collapse. If 1 value is True along the column, it turns that column into true
        site_atoms = res_mask_to_coord_mask(pose, site) #Returns (n_poses, n_max_n_atoms) Returns true if atoms belong to a residue in the site 
        side_chain = build_sidechain_coord_mask(pose) # Returns (n_poses, n_max_n_atoms). Returns true if atoms belong to a side-chain
        coord_mask = site_atoms & side_chain # Returns (n_poses, n_max_n_atoms) #This selects the atoms in the side chains of nearby residues + modified ncaa
        movemap = CartesianMoveMap(coord_mask) #Define the movemap here.
        minimizer_mod = CartesianRelaxMinimizer(movemap) #Construct the minimzer around the movemap here.

        samplers = [create_dunbrack_sampler_from_database(context.parameter_database, DEVICE),
            FixedAAChiSampler(),
            IncludeCurrentSampler()] #samplers = list of rotamers for the model to choose from
        
        def only_site(task): 
            task.restrict_to_repacking() #Focus only on packing not redesigning things
            for s in samplers: 
                task.add_conformer_sampler(s)
            task.disable_packing_by_block_mask(~site) #~site = invert of site

        relaxed = fast_relax(pose, sfxn, num_repeats=5, minimizer=minimizer_mod, task_operations=[only_site]) #Note task_operations is created at blank and requires a function to fill it in when fast_relax is running. Only_site does that. The list outside [only_site] contains a list of functiosn that task_operations will run on
        file_from_pose_stack(relaxed, str(PATH/f'{Path(file).stem}_tmol_relaxed.cif'))
    else:
        relaxed = fast_relax(pose, sfxn, num_repeats=5) 
        file_from_pose_stack(relaxed, str(PATH/f'{Path(file).stem}_tmol_relaxed.cif'))
    return str(PATH/f'{Path(file).stem}_tmol_relaxed.cif')

if __name__ == '__main__':
    print(type(fast_relax_tmol('2AN6_test.cif', chain_id='E', resnum='114', prepare_ligands=True)))

