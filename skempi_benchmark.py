import pandas as pd 
import numpy as np
import csv
from pathlib import Path
from Rosetta_scoring import repeat_design

one_to_three = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
}

def calculate_ddG(dataset):
    df = pd.read_csv(dataset, sep=';')
    R = 0.0019872 #kcal/mol*K
    with open('processed_skempi.csv', 'w') as f:
        writer  = csv.writer(f)
        writer.writerow(['pdb', 'partners', 'mutated_chains', 'experimental_ddG_binding']) 

        for _, row in df.iterrows(): #Itterows return index, series.
            T = float(str(row['Temperature']).split('(')[0])
            k_d_mutant = float(row['Affinity_mut_parsed'])
            k_d_control = float(row['Affinity_wt_parsed'])
            if pd.isna(k_d_mutant) or pd.isna(k_d_control): #Skips value with NaN value
                continue

            ddG = R*T*np.log(k_d_mutant / k_d_control) # Equivalent to (dG(mutant) - dG(control))
            pdb, chain1, chain2 = row['#Pdb'].split('_')

            partner = f'{chain1}_{chain2}'
            mutated_chain = []
            for name in row['Mutation(s)_cleaned'].split(','):
                mutated_chain.append((name[1], name[2:-1], name[-1])) #Order: (Chain, resnum, Amino_acids_to_mutate_to)

            mutated_chain_glued = ','.join(['_'.join(m) for m in mutated_chain])
            writer.writerow([pdb, partner, mutated_chain_glued, ddG]) #Writerows if you want to write more than 1 lines 

structure_path = Path(__file__).parent/'skempi_pdbs'

def batch_substitution(processed_dataset, n_repeats: int=20):
    df = pd.read_csv(processed_dataset)
    mutant_list_final = []
    ddG_final = []
    ddG_binding_final = []
    result_file = Path(processed_dataset).with_name(Path(processed_dataset).stem + '_results.csv')
    columns = ['pdb', 'mutated_chains', 'ddG_binding_experimental', 'in-silico_ddG_binding', 'in-silico_ddG', 'mutant_location', 'ddG_std']   # new: ddG_std

    with open(str(result_file), 'w') as f:
            writer = csv.writer(f)
            writer.writerow(columns)

    for _, row in df.iterrows():  #iterrows returns index, row
        try:
            partner = row['partners']
            coarse_mutated_info = row['mutated_chains'].split(',')
            control_file = str(structure_path/f"{row['pdb']}.pdb") #Outer quote " " must be different from inner quote ''
            file_prefix = row['pdb']

            mod_file_list = []
            mod_file_list += [control_file]

            growing_ddG = []
            growing_ddG_binding = [] #Storing the ddG value for all the running calculation

            growing_std_ddG_binding = []

            for idx, info in enumerate(coarse_mutated_info):  
                chain, resnum, s_c = info.split('_')
                s_c = one_to_three.get(s_c)
                file_prefix = file_prefix + '_' + chain + resnum + s_c
                resnum = int(resnum)
                recent_mutant_path = mod_file_list[-1]
                output = repeat_design(recent_mutant_path, chain, resnum, file_prefix, n_repeats=n_repeats, list_rc=[s_c], round=0, partner=partner, control_file=control_file)
                median_ddG, median_ddG_binding, median_mutant_path, std_ddG_binding = output[s_c]['median_mutant_ddG'], output[s_c]['median_mutant_ddG_binding'], output[s_c]['median_mutant_path'], output[s_c]['std_ddG_binding'] 
                growing_ddG.append(median_ddG)
                growing_ddG_binding.append(median_ddG_binding)
                growing_std_ddG_binding.append(std_ddG_binding)
                control_file = output[s_c]['control_file'] #Update the control file to match the # of relaxation has happened to mutant pose
                mod_file_list.append(str(median_mutant_path))

            mutant_location = mod_file_list[-1]
            ddG = growing_ddG[-1]
            ddG_binding = growing_ddG_binding[-1]
            std_binding = growing_std_ddG_binding[-1]

            with open(str(result_file), 'a') as f:
                writer = csv.writer(f)
                writer.writerow([row['pdb'], row['mutated_chains'], row['ddG_binding'], ddG_binding, ddG, mutant_location, std_binding])

        except Exception as e:
            with open('failed_complexes.txt', 'a') as f:
                f.write(f"{row['pdb']}_{row['mutated_chains']} \t {e} \n")

            mutant_list_final.append('N/A')
            ddG_final.append('N/A')
            ddG_binding_final.append('N/A')
            continue

if __name__ == '__main__':
    batch_substitution('processed_skempi_part1.csv')