import pyrosetta
import pyrosetta.rosetta.core.scoring as score 
from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector, NeighborhoodResidueSelector, NotResidueSelector #Selecting residues in Pyrosetta. NotResidueSelector: Invert of the select one residue.
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pack.task import TaskFactory # # The to-do list of instructions that FastRelax turns into its repacking rules (the PackerTask). Default FastRelax allows all the side chains to move, which is not what we want.
from pyrosetta.rosetta.core.pack.task.operation import RestrictToRepacking, OperateOnResidueSubset, PreventRepackingRLT #REPACKING: Selecting the most favorable rotamers for each side chain (adjust directly to the coordinate). Used to minimize clash. 
#RestrictToRepacking:  # atoms in side chains may only be re-oriented, never swapped to another amino acid. OperateOnResidueSubset: applies an action to a chosen group of residues (glue: action + which residues). PreventRepackingRLT: the action itself: "this residue may not be repacked" (RLT = residue-level task)
import string #From A to W in alphabet
from pyrosetta.rosetta.protocols.relax import FastRelax #Rolates the side chain to relax its energies
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover #Measuring the binding related information tool
from pyrosetta.rosetta.core.pose import DockingPartners
from helper_functions import get_chains, log_result, read_results
pyrosetta.init()
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'

#Hyperparameter: 
score_fxn =  pyrosetta.get_score_function(True) #True = Full-atom. False = Centroid based. Define the score function. Centroid or full atoms function

#Step 1: Go find the module for delta delta G mutation in Pyrosetta
def relax_pose(file: str, chain_id=None, resnum=None, radius: float = 8.0, fast_relax = True): #NOTE: Rosetta energy minimization = Repacking (TaskFactory to restrict what can move and what cannot) + Energy minimization (responsible by Movemap)
    pose = pyrosetta.pose_from_file(str(file)) #Pyrosetta wants string file name
    relax_module = FastRelax(scorefxn_in=score_fxn, standard_repeats=5) 

    if resnum is not None: #Relaxing the modified side chain not the whole complex (IMPORTANCE: Below I am defining the objects first. IN rosetta, .apply() is used to run all the class definition at once, merging them.)
        selected_residue = ResidueIndexSelector(f'{resnum}{chain_id}') #Select only 1 residue. Accept format: resnum_chain_id,chain_id_resnum (To select multiple residues -2 in this case). Or you can do "resnum-resnum_chainid" (#NOTE: _ means no space)
        site = NeighborhoodResidueSelector(selected_residue, radius, True) #Note True is used to include the selected_residue. 
        selection = site.apply(pose) #Applying the selection. Returns a vector_boolean to indicate selection (True/False per residue). Shape (N, )

        mm = MoveMap() #Class defining what is allowed to move in relaxation
        mm.set_bb(False) #Backbone cannot move 
        mm.set_chi(False) #All the side chains are not allowed to move, including phi/psi in here.
        for i in range(1, (pose.size() +1)): 
            if selection[i] == True:
                mm.set_chi(i, True)  #Side chain of residue with index i may move. Note Rosetta uses index =1. 

        no_movement_side =  NotResidueSelector(site) #Choose site rather than the residue (selected_residue) itself because this ncaa side-chain is required to minimize clash with it neighbor also.
        tf = TaskFactory()
        tf.push_back(RestrictToRepacking()) #Push back is just like setting up the variable but do not run yet. No argument in the class here for RestrictToRepacking, it is just a note.
        tf.push_back(OperateOnResidueSubset(PreventRepackingRLT(), no_movement_side)) #OperateOnResidueSubset requires 2 arguments. What to do (Preventrepacking argument here) and to whom (the frozen site in here).

        relax_module.set_task_factory(tf)
        relax_module.set_movemap(mm) #Note backbone has phi and psi, similar version in side-chain is chi. We have chi1, chi2, etc... in side-chains for roltation.

    relax_module.apply(pose)

    return pose

def score_binding(control, mutant, control_relaxed: bool = False, mutant_relaxed: bool=False, partner: str=None): 
    control = relax_pose(control) if not control_relaxed else pyrosetta.pose_from_file(str(control))
 
    mutant = relax_pose(mutant) if not mutant_relaxed else pyrosetta.pose_from_file(str(mutant))

    if partner is None:
        chains_length = {(control.chain_end(c) - control.chain_begin(c) + 1): (control.pdb_info().chain(control.chain_begin(c))) for c in range(1, control.num_chains()+1)} #Rosetta uses index from 1 
        res_length_sorted = sorted([k for k in chains_length.keys()]) #NOTE: Handling Pyrosetta way of measuring chain length and pose length
        
        partners = DockingPartners.docking_partners_from_string(f"{chains_length[res_length_sorted[1]]}_{chains_length[res_length_sorted[0]]}") #Assuming that the pose only 2 two chains 1 protein + 1 peptide (Receptor: A and Binder: B)
    else: #There are more chain than 1 chain as receptor expect something (Ex: "HL_A" first is receptor and A is ligand)
        partners = DockingPartners.docking_partners_from_string(partner)

    Interface_analyzer = InterfaceAnalyzerMover(partners) #Analyzing the receptor chain to the mutant binders. Mutant_chain can represent control_peptide chain since they share the same chain id. 
    Interface_analyzer.set_scorefunction(score_fxn)
    Interface_analyzer.set_compute_interface_sc(False) #Ignoring or muting the interface error 
    
    Interface_analyzer.apply(control)
    d_G_ctrl = Interface_analyzer.get_separated_interface_energy()

    Interface_analyzer.apply(mutant)
    d_G_mut = Interface_analyzer.get_separated_interface_energy()

    score_control = score_fxn(control)
    score_mutant = score_fxn(mutant)

    ddG = score_mutant - score_control #ddG = General structure stability 
    return ddG, d_G_mut - d_G_ctrl

#Step 1.1: Import values from Tmol function for time acceleration
from tmol_bridge import fast_relax_tmol #NOTE: Second option for optimization. Faster than pure Pyrosetta with relax_pose()

#Step 2: Use NCFlow to actually rebuild the cystein-based side chains and score their mutation scores versus the original one. 
from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
from Bio.PDB.Polypeptide import is_aa
import biotite.structure as bstruct #NOTE: THIS provides tool to work the table. Finding bonds, filtering backbone_atoms, joining arrays, etcs
from easydict import EasyDict
from load_checkpoint import load_ncflow
from list_residues import load_model, interface_residues
from helper_functions import single_atom_name
import numpy as np
from pathlib import Path
import sys, types, functools, operator, shutil
from argparse import ArgumentParser
sys.modules.setdefault("dataset", types.ModuleType("dataset")).get_dataloader = lambda *a, **k: None
bstruct.concatenate = lambda arrays: functools.reduce(operator.add, arrays)
from design_peptides_smiles import extract_features
from cnf import CNF
HERE = Path(__file__).parent
sys.path.insert(0, HERE/'ncflow_pipeline'/'ncflow'/'utils') #Only specify the folder location not the exact file in here to look for
from utils.train_utils import recursive_to

ncflow, config = load_ncflow(device=device)
conf_model, _ = load_ncflow(name='conf', device=device) #loading confidence model


def chop_residue(file, previous_id: list = None, peptide_id=None, random: bool=True):
    parser = MMCIFParser(QUIET=True) if Path(file).suffix == ".cif" else PDBParser(Quiet=True) #Note Biopython requires occupancy column to indication how much of the time does the atom spends that position. (Biotite doesn't provide this so you need to add this manually see in substituion() function)
    control_structure = parser.get_structure('x', file)
    model = control_structure[0]
    peptide_id = peptide_id or model.child_list[-1].id #Assuming the structure is complex + 1 peptide. The last structure should be a peptide. (Peptide_id is used for second round modification case)
    interface = interface_residues(model, peptide_id, cutoff=5) #Interface = List containing residues within contact
    previous_id = [] if previous_id == None else previous_id
    candidates = [r for r in interface if is_aa(r, standard=True) and r.id[1] not in previous_id] #Removing the residues to avoid. Remember r.id[1] returns the index of the residue

    if random:
        lucky_number = np.random.randint(0, len(candidates)) 
        lucky_residue = candidates[lucky_number]

        resname = lucky_residue.get_resname()
        chain_id = lucky_residue.get_parent().id
        resnum = lucky_residue.id[1]
        return chain_id, resnum, file, resname
    else: 
        list_resnum = [r.id[1] for r in candidates]
        list_chain_id = [r.get_parent().id for r in candidates]
        list_resname = [r.get_resname() for r in candidates]
        return list_chain_id, list_resnum, file, list_resname #List of chain_id, list of resnumber, control file, and list of resname for interface residues.

import biotite.structure.io as bsio # NOTE: .io only a reading and writing files. Turns cif or pdb file into an array table#Biotite another library such as biopython but it stores structure as a big table rather than nested list like biopython
#NOTE: 3 Different chain id in biotite(chain_id, res_id, res_name, atom_name, element, coord). (self.chain_id = A whole array not individual atom) 
from pymol import cmd
import json 
with open('cys_pool.json', 'r') as file: #Loading side chain files
    s_c_list = json.load(file)

Data_path = Path(__file__).parent/'data'/'ncaa'
pool = torch.load(Data_path/'cys_pool.pth', weights_only=False) #False because the .pth also contains biotite object. Not only torch saved object.
#print(pool['HIS']) #can use type() to check the object type

def substitution(file, chain_id, resnum, s_c, file_prefix: str, relax_function=fast_relax_tmol, control_file=None):  #No parenthases when calling a function if you don't want to add value in there
    st = bsio.load_structure(file, model=1) #Model=1 returns the table for first model only
    #NOTE: Category name: ['chain_id', 'res_id', 'ins_code', 'res_name', 'hetero', 'atom_name', 'element'] (Checked by: get_annotation_categories())
    peptide = st[(st.chain_id == chain_id) & (st.element != 'H')] #Boolean indexing
    peptide.bonds = bstruct.connect_via_residue_names(peptide) #Note bsio when reading the file is just simply atoms with no connectivity. This helps to build bond structure.
    peptide.bonds.remove_aromaticity()
    receptor = st[(st.chain_id != chain_id) & (st.element != 'H')] #Special method to handle True or False with long range array. 
    receptor.bonds = bstruct.connect_via_residue_names(receptor)

    name_residue = peptide.res_name[peptide.res_id == resnum][0] #Name of chosen residue

    peptide_copy = peptide.copy()  
    ncaa = [e for e in pool[name_residue] if e['id'] == s_c][0]
    out, ncaa_structure, ca_coord, parent_res = extract_features(peptide, receptor, resnum, ncaa['biotite'].copy(), ncaa['bond_matrix'], d_aa=False) #Getting the NCFlow to actually run and adds up structure.
    #NOTE: "out" a dictionary of tensor. "ncaa_structure": the template as Biotite table (first 4 backbone atoms hold position and the rest has coordinate 0). ca_coord: Shape (1,3) - used to add back to model output to take back the original structure. Parent_res: the name of substituted residues.
    #NOTE: Inside "out": pos (shape: (1, N, 3) - N being the number of atoms in cropped region including ncaa). "atom_type": (1,N) holds each element index. "atom_type_str": plain list of N atom names. adj: (1,N,N) reflects bond type between each pair of atoms. ncaa_mask, backbone_mask and loss_mask each have shape (1, N). They hold 1s and 0s that say which atoms are new, fixed or allowed to move. mask and complex_mask also have shape (1, N). mask is all 1s, and complex_mask is 1 for existing atoms and 0 for the new ones.
        
    sampler = CNF(ncflow, config).eval()
    sampler.config.sample = EasyDict(num_timesteps=10) #Fast way of creating a dictionary with 1 key "num_timestep" =10). Deciding number of generation step 

    batch = recursive_to(out, device) #transferring all the units to the same device
    z = torch.randn_like(batch['pos']) #Note decoder_euler in CNF will fix all back all the positiosn for atoms that shouldn't move, leaving the ncaa atoms move only.  
    traj, conf = sampler.decode_euler(z, batch, conf_model) #NOTE: Find a way to plot CONF in PYMOL to see structure.
    guessed_structure = traj[-1] #Note traj[-1] = traj[-1,:,:,:]. This has shape [1, 1, N, 3]
    mask = batch['ncaa_mask'] == 1 #1 = True and 0 = False for position being switched. 
    ncaa_res_struct = guessed_structure[mask].cpu().numpy() + ca_coord
    conf_new = conf[-1][mask].cpu().numpy() #Confidence module from NCFlow with plddt. 
        
    #Merging the coordinate back to the original 
    frag1 = peptide_copy[peptide.res_id < resnum]
    frag2= peptide_copy[peptide.res_id > resnum]
    ncaa_structure.coord = ncaa_res_struct
    ncaa_structure.res_name[:] = s_c #Adding name for the new residue. You need indexing via [:] to address each atom invidiually, especially working with a large table.
    assert len(s_c) == 3, print(f'Error. Side chain (s_c) should be only 3 letters long. Current length {len(s_c)}')
    peptide_copy = frag1 + ncaa_structure + frag2 #Merging method in Biotite style
    modified_complex = receptor + peptide_copy #Receptor chain (A) goes first then followed by peptide (chain B) here)
    mask_new_atoms = (modified_complex.chain_id == chain_id) & (modified_complex.res_id == resnum) #Still maintain the original shape. (Numpy's rule)
    modified_complex.add_annotation('b_factor', dtype=float) #Note .add_annotation() is used to create a new column - named "b_factor" in this case.
    modified_complex.b_factor[:] = 100.0 #Fill in all the value. 
    modified_complex.b_factor[mask_new_atoms] = conf_new 
    modified_complex.add_annotation('occupancy', dtype=float) #Creating occupancy column
    modified_complex.occupancy[:] = 1.0 #Assuming 1.0 for all the atoms
    single_name_chain_complex = single_atom_name(modified_complex) #Make every chain to become independent letter to fit Rosetta requirement


    #Saving structures
    outpath = HERE/'draft_modified_structure'/file_prefix
    outpath.mkdir(parents=True, exist_ok=True) #Parents=True create nested folders if subfolders do not exist.
    bsio.save_structure(outpath/f'{file_prefix}_({parent_res}{resnum}_{s_c})_confidence_included.cif', single_name_chain_complex)
    print(f'Saved structure to "{file_prefix}_{parent_res}{resnum}_by_{s_c}.cif" ')
    confidence_path = outpath/f'{file_prefix}_({parent_res}{resnum}_{s_c})_confidence_included.cif'
    cif_path = outpath/f'{file_prefix}_({parent_res}{resnum}_{s_c}).cif'
    control_path = outpath/f'{file_prefix}_({parent_res}{resnum}_{s_c})_control.cif'

    #Relaxing the side chain and area surrounding it (boundary: 8 angstrom)
    relaxed_pose = relax_function(confidence_path, chain_id, resnum)
    relaxed_pose.dump_cif(str(cif_path))

    control = bsio.load_structure(control_file, model=1) if control_file is not None else bsio.load_structure(file, model=1)
    control = control[control.element != 'H'] #Removing H from the structure to let Rosetta to rebuild it, like it did to mutant. 
    control = control[control.chain_id != chain_id] + control[control.chain_id == chain_id] #Following pattern in modified_complex
    bsio.save_structure(control_path, control)

    control_relax_pose = relax_function(control_path, chain_id, resnum)
    control_relax_pose.dump_cif(str(control_path))

    return cif_path, control_path, confidence_path

#Part 3: Creating synthetic data
def one_trial(control, chain_id, resnum, s_c, file_prefix, partner:str=None, control_file=None):
    path, control_path, confidence_path = substitution(control, chain_id, resnum, s_c, file_prefix, control_file=control_file)
    ddG, ddG_binding = score_binding(control_path, str(path), control_relaxed=True, mutant_relaxed=True, partner=partner)
    return ddG, ddG_binding, path, confidence_path, control_path

def repeat_design(file, chain_id, resnum, path_prefix: str, n_repeats, list_rc, round, rerun_time: int = None, partner:str=None, control_file: str=None): #Inspired by Flex ddG: https://pubs.acs.org/jpcbfk/article-pdf/122/21/5389/11041878/jp7b11367.pdf (Both control + mutant: 1 global relaxation with Fastrelax + 1 residue relaxation surrounding the modified NCAA only). Partner = Multi-chain supports
    trash_relaxed_repo = HERE/'trash_ignore_relaxed_control'
    trash_relaxed_repo.mkdir(parents=True, exist_ok=True)

    trials_csv = HERE/'log_results'/f'trials_{path_prefix}_{chain_id}{resnum}.csv' #Progress file: one row per finished trial. Read back here so a crashed run can resume.
    done = {} #(repeat, ncaa) -> (ddG, ddG_binding, path) for trials already saved. read_results returns strings, hence the int()/float()/Path() conversions.
    for row in read_results(trials_csv):
        if Path(row['file']).exists(): #A trial whose structure file is gone is treated as not done and gets recomputed.
            done[(int(row['repeat']), row['ncaa'])] = (float(row['ddG']), float(row['ddG_binding']), Path(row['file']))

    comprehensive_data = {k: [] for k in list_rc} #Returning dict per side_chains. Each value inside dict (ddG, ddG_binding, path_to_generated_structure)
    super_real_data = {k: {} for k in list_rc}
    
    path = trash_relaxed_repo/f'{path_prefix}_{chain_id}{resnum}_relaxed.cif'
    if not path.exists():                                         # relaxed once; a rerun reuses the file
        fast_relax_tmol(file, prepare_ligands=False).dump_cif(str(path))

    path_control = None
    if control_file is not None:                                  # step 1 can pass None: the control is then made from `path`
        path_control = trash_relaxed_repo/f'{path_prefix}_{chain_id}{resnum}_relaxed_control.cif'
        if not path_control.exists():
            fast_relax_tmol(control_file, prepare_ligands=False).dump_cif(str(path_control))

    for repeat_idx in range(n_repeats):
        for s_c in list_rc:
            if (repeat_idx, s_c) in done:
                ddG_value, ddG_binding_value, mut_path = done[(repeat_idx, s_c)] #Already saved: take it from the csv instead of recomputing
                control_path = mut_path.with_name(mut_path.stem + '.cif') #With_name() returns a new path in the same folder with only the file name replaced but folders are kept the same.
            else:
                name_prefix = f'{path_prefix}_rep{repeat_idx}_rerun_{rerun_time}' if rerun_time is not None else f'{path_prefix}_rep{repeat_idx}'
                ddG_value, ddG_binding_value, mut_path, _, control_path = one_trial(path, chain_id, resnum, s_c, file_prefix=name_prefix, partner=partner, control_file=control_file)
                log_result(trials_csv, round=round, repeat=repeat_idx, chain=chain_id, resnum=resnum, ncaa=s_c, ddG=ddG_value, ddG_binding=ddG_binding_value, file=str(mut_path)) #Full path (not just the name) so a resume can find the file again
            comprehensive_data[s_c].append((ddG_value, ddG_binding_value, mut_path, control_path))

    for k in comprehensive_data.keys():
        comprehensive_data[k].sort(key=lambda t: t[1]) #Sort the list of tuples based on the ddG_binding_value (used for Mutant_path arrangement). Note "key=" is used to specify the position for comparison especially our factor is simply a tuple in this case.
        ddG = []
        ddG_binding = []
        Mutant_path = []
        control_path_list = []
        for a, b, c, d in comprehensive_data[k]:
            ddG.append(a)
            ddG_binding.append(b)
            Mutant_path.append(c)
            control_path_list.append(d)
        mean_ddG = np.mean(np.array(ddG))
        mean_ddG_binding = np.mean(np.array(ddG_binding))
        std_ddG = np.std(np.array(ddG))
        std_ddG_binding = np.std(np.array(ddG_binding))

        median_mutant_path = Mutant_path[len(Mutant_path)//2] #Returning the median (#NOTE can change to last structure) structure as the representative structure for continuing modification.
        control_path = control_path_list[len(Mutant_path)//2]
        median_mutant_ddG = ddG[len(Mutant_path)//2]
        median_mutant_ddG_binding = ddG_binding[len(Mutant_path)//2]
        super_real_data[k] = {'mean_ddG': mean_ddG, 'mean_ddG_binding': mean_ddG_binding,'std_ddG': std_ddG, 'std_ddG_binding': std_ddG_binding, 'median_mutant_path': median_mutant_path, 'median_mutant_ddG': median_mutant_ddG, 'median_mutant_ddG_binding': median_mutant_ddG_binding, 'control_file': control_path}
    return super_real_data

def iteration(relaxed_control, file_prefix, list_sc, resnum, chain_id, n_repeats, round, mean_baseline: float = 1,  std_baseline: float = 3, outpath: Path = None, starting_pose: Path = None, repeating: bool=False, rerun_time: int = None): #Repeats adds how many different channels for the same mutations runs.
    history_best_combination = []

    source = relaxed_control if starting_pose is None else starting_pose
    repeat_design_data = repeat_design(source, chain_id, resnum, file_prefix, n_repeats, list_sc, round, rerun_time=rerun_time)

    for s_c, d in repeat_design_data.items(): 
        keep = True
        if (d['mean_ddG'] > mean_baseline or d['mean_ddG_binding'] > mean_baseline) or (d['std_ddG'] > std_baseline or d['std_ddG_binding'] > std_baseline):
            continue #Remove structures that does not pass the baseline
        else:  
            median_mutant_path = d['median_mutant_path']
            median_mutant_path_split = median_mutant_path.stem.split('_')
            modified_save_name_for_median_mutant = median_mutant_path_split[0] + '_' + median_mutant_path_split[2] + '_' + median_mutant_path_split[3] + '.cif'
            final_path = outpath/modified_save_name_for_median_mutant
            median_mutant_ddG = d['median_mutant_ddG']
            median_mutant_ddG_binding = d['median_mutant_ddG_binding']
            #!Claude wrote this: results table is now one csv per residue (scan_<prefix>_<chain><resnum>.csv) because parallel workers must not write into the same csv. Join the csv files afterwards for one table.
            log_result(HERE/'log_results'/f'scan_{file_prefix}_{chain_id}{resnum}.csv', chain=chain_id, resnum=resnum, ncaa= s_c, ddG = f"{median_mutant_ddG:.5f}", ddG_binding = f"{median_mutant_ddG_binding:.5f}", ddG_mean=f"{d['mean_ddG']:.5f}", ddG_binding_mean=f"{d['mean_ddG_binding']:.5f}", kept=keep, file=str(final_path), round=round) #Note for f"{d['mean_ddG_binding']:.5f}" always use double quote "here" to differentiate the inside and the outside, which uses single quotation.
            shutil.move(median_mutant_path, final_path) #Moving the files from old draft folder to the actual training file. .3f use 3 floats after the decimal place.
            history_best_combination.append((resnum, s_c, final_path))

    #Can modify the structure to keep only the top 5 best designs with highest effect ddG_binding
    return history_best_combination
    
                     
#!Claude wrote this (start): parallel running, one residue per worker process. Everything down to the matching (end) line was copied from Rosetta_scoring_merged.py.
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
def run_residues_parallel(jobs, n_workers):
    """jobs: list of (chain_id, resnum, kwargs for iteration). Runs ONE residue per worker process.
    Yields (chain_id, resnum, combination) as each residue finishes. A residue that crashes is reported and skipped (its trials_*.csv keeps the progress, so re-running resumes it).
    'spawn' = every worker is a fresh Python that imports this file => own PyRosetta, own NCFlow models, own GPU context (nothing is shared, so nothing can clash)."""
    if n_workers <= 1: #No pool: same behaviour as the old sequential loop
        for chain_id, resnum, kw in jobs:
            yield chain_id, resnum, iteration(resnum=resnum, chain_id=chain_id, **kw)
        return
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context('spawn')) as ex:
        futures = {ex.submit(iteration, resnum=resnum, chain_id=chain_id, **kw): (chain_id, resnum) for chain_id, resnum, kw in jobs}
        for fut in as_completed(futures): #as_completed = whichever residue finishes first comes first
            chain_id, resnum = futures[fut]
            try:
                yield chain_id, resnum, fut.result()
            except Exception as e:
                print(f'Residue {chain_id}{resnum} FAILED: {type(e).__name__}: {e}. Re-run to resume it.')
#!Claude wrote this (end)

#!Claude wrote this: n_workers argument added to score_eval, and list_rc turned into a list (below), for the parallel run.
def score_eval(file, resnum_ref=None, list_rc: dict = s_c_list.keys(), n_rounds: int = 5, n_repeats: int=50, n_workers: int = 4, mean_baseline: int = 0, std_baseline: float = 1, rerun_time: int = None): #NOTE: n_rounds = Number of interation. n_rounds =5, which correlates to 6 substitution maximum. n_workers = residues processed at the same time (round 1 only)
    #!Claude wrote this
    list_rc = list(list_rc) #dict_keys cannot be sent to another process (not picklable)
    chain_fixed_file = get_chains(file)
    relaxed_control = fast_relax_tmol(chain_fixed_file, prepare_ligands=False) #Prepare_ligands=False because there is no NCAA residue in here
    repository = HERE/'complex_relaxed_pose_repo'
    repository.mkdir(parents=True, exist_ok=True)
    control_path = repository/f'{Path(file).stem}_relaxed.cif'
    if not control_path.exists():
        relaxed_control.dump_cif(str(control_path))  #dump_cif requires the "string Path object" to the link.

    path_prefix = Path(file).stem.split('_')[0] #.stem returns a str list.

    list_chain_id, list_resnum, _, _ = chop_residue(control_path, resnum_ref, random=False)
    outpath = HERE/'training_poses'
    outpath_1 = outpath/'sub_1'
    outpath_1.mkdir(parents=True, exist_ok=True)

    survived_structure = {} #Survival dict of improved structures. {'number of substituted_side chains': {structures}}
    
    for idx in range(n_rounds): 
        if idx == 0: 
            survived_structure[str(idx+1)] = {}
            outpath_n = outpath/f'sub_{idx+1}'
            outpath_n.mkdir(parents=True, exist_ok=True)

            #!Claude wrote this: round 1 builds one job per interface residue and runs them in parallel (replaces the old sequential for-loop over residues).
            jobs = [(list_chain_id[index], list_resnum[index], dict(relaxed_control=control_path, file_prefix=path_prefix, list_sc=list_rc, n_repeats=n_repeats, round=idx, outpath=outpath, mean_baseline=mean_baseline, std_baseline=std_baseline, rerun_time=rerun_time)) for index in range(len(list_resnum))] #One job per interface residue
            for chain_id, resnum, combination in run_residues_parallel(jobs, n_workers):
                for resnum, _, structure in combination:
                    survived_structure[str(idx+1)][structure] = {'used_res_num': []} #resnum = lucky number
                    survived_structure[str(idx+1)][structure]['used_res_num'].append(resnum)
        else:
            survived_structure[str(idx+1)] = {}
            outpath_n = outpath/f'sub_{idx+1}'
            outpath_n.mkdir(parents=True, exist_ok=True)

            for modified_structure in survived_structure[str(idx)].keys(): 
                list_chain_id_n, list_resnum_n, _, _= chop_residue(modified_structure, previous_id=survived_structure[str(idx)][modified_structure]['used_res_num'], random=False)
                for index in range(len(list_resnum_n)):
                    chain_id_n = list_chain_id_n[index]
                    resnum_n = list_resnum_n[index]
                    combination = iteration(control_path, path_prefix, list_rc, resnum_n, chain_id_n, n_repeats, round=idx, outpath=outpath_n,starting_pose= modified_structure, mean_baseline=mean_baseline, std_baseline=std_baseline, rerun_time=rerun_time)
                    for resnum, _, structure in combination: 
                        survived_structure[str(idx+1)][structure] = {'used_res_num': survived_structure[str(idx)][modified_structure]['used_res_num'].copy()} #resnum = lucky number. Used in id in previous structure
                        survived_structure[str(idx+1)][structure]['used_res_num'] += [resnum]

    print('Finished iteration')


from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
def score_eval_mini(file, resnum, chain_id, aa_replace: str): #aa_replace should be 3 letters
    chain_fixed_file = get_chains(file)
    relaxed_control = relax_pose(chain_fixed_file)
    pdb_id = Path(file).stem.split('_')[0]
    Control_path = HERE/'complex_relaxed_pose_repo'/f'eval_mini_{pdb_id}_{resnum}{chain_id}_chains_fixed.cif' #Better to have any variable to exist outside first rather than inside f'string.
    relaxed_control.dump_cif(str(Control_path))

    r_c_copy = relaxed_control.clone() #Rosetta has no copy() method
    residue_index = r_c_copy.pdb_info().pdb2pose(chain_id, resnum) #pdb2pose returns pyrosetta index  (1,2,3,...) from chain_id and resnum in pdb. 
    mutation = MutateResidue(residue_index, aa_replace.upper())
    mutation.apply(r_c_copy)

    Mutant_dir = HERE/'eval_mini_mutant'
    Mutant_dir.mkdir(parents=True, exist_ok=True)
    Mutant_path = Mutant_dir/f'mutant_{pdb_id}_{resnum}{chain_id}_to_{aa_replace.upper()}_chains_fixed.cif' #Chains_fixed to avoid score_binding to rerun get_chains again.
    r_c_copy.dump_cif(str(Mutant_path))
    relaxed_mutant = relax_pose(str(Mutant_path), chain_id=chain_id, resnum=resnum)
    relaxed_mutant.dump_cif(str(Mutant_path))

    ddG, ddG_binding = score_binding(str(Control_path), str(Mutant_path), control_relaxed=True,mutant_relaxed=True) #Reason: Mutant is created from the 
    return ddG, ddG_binding
    

#Visualize confidence of reconstruction in Pymol:     
def show_in_pymol(parent_res, s_c, chain_id, resnum):
    cmd.reinitialize()
    cmd.load(f'substitued_{parent_res}_by_{s_c}.cif', 'complex')
    sel = f'chain {chain_id} and resi {resnum}'
    cmd.show('sticks', sel)
    cmd.spectrum('b', 'red_yellow_green', sel, minimum=0, maximum=100) #Spectrum = Annotation. 'b' = 'b-factors' annotation
    cmd.show('cartoon', 'complex')



if __name__ == '__main__':
    #!Claude wrote this: OMP_NUM_THREADS and n_workers added for the parallel run.
    import os
    os.environ['OMP_NUM_THREADS'] = '1' #Set BEFORE the workers start (they inherit it): stops each worker's torch/numpy from grabbing every core and fighting the others
    score_eval('2AN6_test_chains_fixed.cif', n_repeats=1, n_workers=4, mean_baseline=1, std_baseline=2)
    