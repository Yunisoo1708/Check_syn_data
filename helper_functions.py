import string #From A to W in alphabet
import biotite.structure.io as bsio
import string
from pathlib import Path
from pymol import cmd
#Helper function
def single_atom_name(structure): #Assuming biotite format. Changing residue id from e.g. A2 to C or B
    structure_copy = structure.copy()
    letter_list = [l for l in string.ascii_uppercase]
    mapping = {}
    for c in list(dict.fromkeys(structure.chain_id)): #Fromkeys() makes dictionary from a sequence. NOTE: All repeated keys are merged into one big key!
        if len(c) == 1: 
            letter_list.remove(c)

    mapping = {c: (c if len(c)==1 else letter_list.pop(0)) for c in list(dict.fromkeys(structure.chain_id))} #Trick .pop can both remove the character from the list and reuse it for the new one
    #NOTE: If you include else after if then always uses for after those boolean statement
    for old, new in mapping.items(): #Always think of the solution in terms of boolean indexing
        structure_copy.chain_id[structure.chain_id == old] = new
    return structure_copy    

def get_chains(file):
    if Path(file).stem.endswith('chains_fixed'):
        return Path(file)
    
    alphabet = string.ascii_uppercase
    mapping = {idx: letter for idx, letter in enumerate(alphabet)}
    cmd.load(file, 'struc')
    for idx, c in enumerate(cmd.get_chains('struc')):
        cmd.alter(f'chain {c}', f"chain='{mapping.get(idx)}'") #Changing the chain identity
    cmd.rebuild()
    file = Path(file)
    new_path = file.parent / f'{file.stem}_chains_fixed.cif'
    cmd.save(str(new_path), 'struc') #Save = Path in str and structure name.
    cmd.delete('struc') #Delete the 'struc' to let another subject to be created with the same name object. Used in score_binding function
    return new_path #Return a Path object.

import csv
#Columns of the results table. One row = one substituted structure (one residue + one side chain).
RESULT_COLUMNS = ['round', 'chain', 'resnum', 'parent_res', 'ncaa', 'ddG', 'ddG_binding', 'conf_mean', 'kept', 'file', 'repeat', 'ddG_mean', 'ddG_binding_mean'] #Old columns keep their positions (existing csv files stay aligned); the *_mean columns are new and sit at the end

def log_result(csv_path, **values):
    """Add ONE row to a CSV table. Creates the file (with the header) the first time.
    Example: log_result('results.csv', round=1, chain='B', resnum=118, parent_res='ALA', ncaa='CSO',
                        ddG=66.2, ddG_binding=8.3, kept=False, file='x.cif')
    Columns you leave out stay empty. A name that is not in RESULT_COLUMNS raises ValueError (catches typos)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS) #DictWriter matches each key of the dict to a column by name.
        if is_new:
            writer.writeheader()
        writer.writerow(values)

def read_results(csv_path):
    """Read back a table written by log_result. Returns a list of dicts (one per row), or [] if the file does not exist yet.
    NOTE: every value comes back as a string, so convert with int()/float() where needed."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    with open(csv_path, newline='') as f:
        return list(csv.DictReader(f)) #DictReader is the reading twin of DictWriter: each row becomes {column name: value}.

