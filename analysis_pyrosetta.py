import pyrosetta
from pyrosetta.rosetta.core.scoring import name_from_score_type
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
pyrosetta.init()
#NOTE: .apply() only works for objects that operate directly on the structure and returns nothing or returns True/False per residue. Score function, which returns a list of scores, require to have sf(pose) format.

def pyrosetta_score(pose, score_function): #Assuming that pose has been scored by the score function in Pyrosetta. Pose should be a string name for the location
    pose = pyrosetta.pose_from_file(pose)
    score_function(pose) #Score_function = Object class.
    E = pose.energies().total_energies() #E is basically the stored energies for the whole complex. Including many types of energy that is not exclusive to non-zero term
    w = score_function.weights() #Note E = total = w1·fa_atr + w2·fa_rep + w3·fa_sol + w4·fa_elec + w5·hbond_sc + ...

    terms = {}
    for w_non_zero in score_function.get_nonzero_weighted_scoretypes(): #Returns the term in which whose weight isn't 0. W_non_zero = name of non-zero wieghts in score function.
        name = name_from_score_type(w_non_zero)
        terms[name] = w[w_non_zero] * E[w_non_zero]

    return terms

def pyrosetta_score_comparison(pose1, pose2, score_function):
    terms_1 = pyrosetta_score(pose1, score_function)
    terms_2 = pyrosetta_score(pose2, score_function)
    general_dict = {}
    general_dict[Path(pose1).stem] = terms_1 #Note {terms_1} would make a set (unhashable dict error). Just store the dictionary itself.
    general_dict[Path(pose2).stem] = terms_2
    return general_dict

def plot(general_dict, pose1, pose2, **kwargs): #Note kwargs returns a dictionary of title = Value into {title: Value}
    #Data unpacking 
    Pose1_name = Path(pose1).stem
    Pose2_name = Path(pose2).stem 
    term_1, term_2 = general_dict[Pose1_name], general_dict[Pose2_name]
    categories = [cate for cate in general_dict[Pose1_name].keys()]
    values_pose1 = [term_1[val] for val in categories]
    values_pose2 = [term_2[val] for val in categories]

    #Plotting. Pay attention to how I create plot range here.
    plot_range = np.arange(len(categories)) #0,1,2,3...,len-1
    w = 0.4 #Width of each bar
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 6)) #Gives nrows*ncols ax in totoal. CAn use ax[0,0] for example to index in multple axes figure
    ax.bar(plot_range-w/2, values_pose1, width=w, label=Pose1_name) #Order where (Defining the center), how tall, thickness, and legend text
    ax.bar(plot_range+w/2, values_pose2, width=w, label=Pose2_name)
    ax.axhline(0, color='black', linewidth=0.8) #Zero line
    ax.set_xticks(plot_range)
    ax.set_xticklabels(categories, rotation=45, ha='right') #rotation avoids overlapping names
    ax.set_title('Bar plot of Rosetta Energy')
    ax.set_ylabel('Rosetta Energy Unit (REU) - Lower better')
    ax.legend() #Needs label= in the bars above
    fig.tight_layout() #Keeps the rotated labels inside the figure
    fig.savefig(kwargs.get('outfile', 'bar_plot.png'), dpi=200)
    plt.close(fig)



if __name__ == "__main__":
    score_fxn = pyrosetta.get_score_function(True)
    structure_1 = 'complex_relaxed_pose_repo/2AN6_test_relaxed_chains_fixed.cif' #Before relaxation
    structure_2 = 'draft_modified_structure/2AN6_(VAL120_CSO)_chains_fixed.cif' #After relaxation
    general_dict = pyrosetta_score_comparison(structure_1, structure_2, score_fxn)
    plot(general_dict, structure_1, structure_2, outfile='bar_plot.png')

