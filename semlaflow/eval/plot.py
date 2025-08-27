import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, DataStructs
from itertools import combinations
import seaborn as sns
import os
from rdkit import Chem

def plot_similarity_opt(df_plot, title_suffix):
    sns.set(style="whitegrid")

    # Create the jointplot
    g = sns.jointplot(
        data=df_plot,
        x='sims_surf_target_relax_esp_aligned',
        y='sims_pharm_target_relax_esp_aligned',
        hue='method',
        kind='scatter',
        palette='Set2',
        alpha=0.4,
        height=7,
        marginal_kws=dict(common_norm=False, fill=True)
    )

    # Add KDE contours for each method
    for method in df_plot['method'].unique():
        subset = df_plot[df_plot['method'] == method]
        sns.kdeplot(
            data=subset,
            x='sims_surf_target_relax_esp_aligned',
            y='sims_pharm_target_relax_esp_aligned',
            ax=g.ax_joint,
            levels=5,
            linewidths=1,
            alpha=0.5
        )

    # Set axis labels and limits
    g.set_axis_labels("Surface Similarity", "Pharmacophore Similarity", fontsize=12)
    g.ax_joint.set_xlim(0, 1.)
    g.ax_joint.set_ylim(0, 1.)

    # Add gridlines
    g.ax_joint.grid(True, linestyle='--', alpha=0.3)

    # Add marginal titles
    g.ax_marg_x.set_title("Distribution of Surface Similarity", fontsize=10)
    g.ax_marg_y.annotate(
        "Distribution of Pharmacophore Similarity",
        xy=(1.05, 0.5),
        xycoords='axes fraction',
        rotation=270,
        ha='center',
        va='center',
        fontsize=10
    )

    # Add main title
    g.fig.suptitle(f'Surface vs Pharmacophore Similarity {title_suffix}', fontsize=14)
    plt.subplots_adjust(top=0.92)

    plt.show()


def plot_similarity_opt(df_plot, title_suffix):
    sns.set(style="whitegrid")

    # Define a custom color palette with high contrast
    custom_palette = {
        'Integrate-interpolate': '#ff7f0e',  # Orange
        'Replacement-guidance': '#1f77b4' , # Blue
        'ShEPhERD': '#2ca02c'  # Green
    }

    # Ensure 'SHEPHERD' is plotted last by sorting the dataframe
    method_order = ['Integrate-interpolate', 'Replacement-guidance', 'ShEPhERD']
    df_plot['method'] = pd.Categorical(df_plot['method'], categories=method_order, ordered=True)
    df_plot = df_plot.sort_values('method')

    # Create the jointplot
    g = sns.jointplot(
        data=df_plot,
        x='sims_surf_target_relax_esp_aligned',
        y='sims_pharm_target_relax_esp_aligned',
        hue='method',
        kind='scatter',
        palette=custom_palette,
        alpha=0.5,
        height=7,
        marginal_kws=dict(common_norm=False, fill=True)
    )

    # Add KDE contours for each method
    for method in method_order:
        subset = df_plot[df_plot['method'] == method]
        sns.kdeplot(
            data=subset,
            x='sims_surf_target_relax_esp_aligned',
            y='sims_pharm_target_relax_esp_aligned',
            ax=g.ax_joint,
            levels=6,
            linewidths=2,
            alpha=0.6,
            color=custom_palette[method]
        )

    # Set axis labels and limits
    g.set_axis_labels("Surface Similarity", "Pharmacophore Similarity", fontsize=14)
    g.ax_joint.set_xlim(0, 1.)
    g.ax_joint.set_ylim(0, 1.)

    # Add gridlines
    g.ax_joint.grid(True, linestyle='--', alpha=0.3)

    # Add marginal titles
    g.ax_marg_x.set_title("Distribution of Surface Similarity", fontsize=14)
    g.ax_marg_y.annotate(
        "Distribution of Pharmacophore Similarity",
        xy=(1.05, 0.5),
        xycoords='axes fraction',
        rotation=270,
        ha='center',
        va='center',
        fontsize=14
    )

    # Add main title
    g.fig.suptitle(f'Surface vs Pharmacophore Similarity {title_suffix}', fontsize=16)
    plt.subplots_adjust(top=0.92)

    plt.show()


import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

def plot_similarity_opt_improved(df_plot, title_suffix):
    sns.set(style="whitegrid")

    # Define a custom color palette with high contrast
    custom_palette = {
        'Integrate-interpolate': '#ff7f0e',  # Orange
        'Replacement-guidance': '#1f77b4',  # Blue
        'ShEPhERD': '#2ca02c'  # Green
    }

    # Create a FacetGrid to separate methods into different panels
    g = sns.FacetGrid(
        df_plot,
        col="method",
        col_order=['Integrate-interpolate', 'Replacement-guidance', 'ShEPhERD'],
        col_wrap=3,
        height=4,
        sharex=True,
        sharey=True
    )

    # Iterate over axes and plot manually with correct color
    for ax, method in zip(g.axes.flat, ['Integrate-interpolate', 'Replacement-guidance', 'ShEPhERD']):
        subset = df_plot[df_plot['method'] == method]
        sns.scatterplot(
            data=subset,
            x='sims_surf_target_relax_esp_aligned',
            y='sims_pharm_target_relax_esp_aligned',
            alpha=0.5,
            color=custom_palette[method],
            ax=ax
        )
        sns.kdeplot(
            data=subset,
            x='sims_surf_target_relax_esp_aligned',
            y='sims_pharm_target_relax_esp_aligned',
            levels=3,
            linewidths=0.8,
            alpha=0.3,
            color=custom_palette[method],
            ax=ax
        )
        ax.set_title(method)

    # Set axis labels and limits
    g.set_axis_labels("Surface Similarity", "Pharmacophore Similarity")
    g.set(xlim=(0, 1), ylim=(0, 0.5))

    # Add main title
    plt.subplots_adjust(top=0.85)
    g.fig.suptitle(f'Surface vs Pharmacophore Similarity {title_suffix}', fontsize=14)

    plt.show()




# def plot_similarity_opt(df_plot, title_suffix):
#     fig, ax = plt.subplots(figsize=(6, 5))
#     for method in df_plot['method'].unique():
#         subset = df_plot[df_plot['method'] == method]
#         ax.scatter(subset['sims_surf_target_relax_esp_aligned'],
#                    subset['sims_pharm_target_relax_esp_aligned'],
#                    label=method, alpha=0.5, s=15)
#     ax.set_xlabel('ESP Surface Similarity')
#     ax.set_ylabel('Pharmacophore Similarity')
#     ax.set_title(f'ESP vs Pharmacophore Similarity {title_suffix}')
#     ax.legend()
#     plt.tight_layout()
#     plt.show()


# Sample DataFrame for demonstration (replace with actual data)
# Assuming df_plot is already defined with columns: 'sims_surf_target_relax_esp_aligned' and 'method'

# Example function to plot KDE and swarmplot for ESP Surface Similarity



def plot_pharmacophore_similarity_distribution(df_plot):
    # Drop missing values
    df_plot = df_plot.dropna(subset=['sims_pharm_target_relax_esp_aligned', 'method'])

    # Set Seaborn style
    sns.set(style="whitegrid", context="talk")

    # Create the KDE plot
    plt.figure(figsize=(9, 6))
    sns.kdeplot(
        data=df_plot,
        x='sims_pharm_target_relax_esp_aligned',
        hue='method',
        common_norm=False,
        bw_adjust=0.5,
        linewidth=2.2,
        fill=False,
        palette="Set2"
    )

    # Customize plot aesthetics
    plt.xlabel("Pharmacophore Similarity", fontsize=13)
    plt.ylabel("Density", fontsize=13)
    plt.xlim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.3)
    # plt.title("Distribution of Pharmacophore Similarity", fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_graph_similarity_distribution(df, similarity_col='graph_similarities', method_col='method'):
    # Drop missing or invalid values
    df = df.dropna(subset=[similarity_col, method_col])

    # Rename column for display
    df = df.rename(columns={method_col: "Method"})

    # Set modern Seaborn style
    sns.set(style="whitegrid", context="talk")

    # Create the KDE plot
    plt.figure(figsize=(9, 6))
    sns.kdeplot(
        data=df,
        x=similarity_col,
        hue='Method',
        common_norm=False,
        bw_adjust=0.5,
        linewidth=2.2,
        fill=False,
        palette="Set2"
    )

    # Customize plot aesthetics
    # plt.title("NP2 - Graph Similarity Distribution", fontsize=16, weight='bold')
    plt.xlabel("Graph Similarity", fontsize=13)
    plt.ylabel("Density", fontsize=13)
    plt.xlim(0, 1)  # Ensure x-axis always ranges from 0 to 1
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()



def compute_diversity(df, molblock_col='molblocks', method_col='method', nbits=2048, radius=2):
    methods = df[method_col].unique()
    similarity_data = []
    for method in methods:
        df_method = df[df[method_col] == method]
        molblocks = df_method[molblock_col].dropna().astype(str)
        smiles_list = []
        for mb in molblocks:
            mol = Chem.MolFromMolBlock(mb, sanitize=False)
            if mol:
                smiles = Chem.MolToSmiles(mol)
                if smiles:
                    smiles_list.append(smiles)
        mols = [Chem.MolFromSmiles(smi) for smi in smiles_list if smi]
        fps = [rdMolDescriptors.GetMorganFingerprintAsBitVect(m, radius=radius, nBits=nbits) for m in mols if m]
        sims = [
            DataStructs.TanimotoSimilarity(fp1, fp2)
            for fp1, fp2 in combinations(fps, 2)
        ]
        similarity_data.extend([(method, sim) for sim in sims])
    sim_df = pd.DataFrame(similarity_data, columns=['method', 'similarity'])
    plt.figure(figsize=(8, 5))
    sns.kdeplot(data=sim_df, x='similarity', hue='method', common_norm=False, bw_adjust=0.5)
    plt.title("Pairwise Tanimoto Similarity Distributions")
    plt.xlabel("Tanimoto similarity")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.show()



def draw_top_mols_with_scores(top_mols, scores_df, filename="top_mols_annotated.png"):
    """
    Draws top molecules with annotated scores.

    Parameters:
    - top_mols: list of RDKit Mol objects
    - scores_df: DataFrame with columns ['SA_scores', 'sims_pharm_target_relax_esp_aligned', 'sims_surf_target_relax_esp_aligned']
                 Must be the same length/order as top_mols
    - filename: output image filename
    """
    for mol in top_mols:
        Chem.rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(300 * len(top_mols), 300, 300, 300)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.showAtomNumbers = False
    opts.addStereoAnnotation = True
    opts.explicitMethyl = True
    opts.bondLineWidth = 2.0
    opts.fixedBondLength = 25
    opts.minFontSize = 1  # must be int
    opts.legendFontSize = 18

    legends = [
        f"SA: {row['SA_scores']:.2f}\n\n\nPharm: {row['sims_pharm_target_relax_esp_aligned']:.2f}\n\n\nESP: {row['sims_surf_target_relax_esp_aligned']:.2f}"
        for i, row in scores_df.iterrows()
    ]

    drawer.DrawMolecules(top_mols, legends=legends)
    drawer.FinishDrawing()

    with open(filename, "wb") as f:
        f.write(drawer.GetDrawingText())


from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from itertools import combinations

def compute_diversity_hist(df,
                           molblock_col='molblocks',
                           method_col='method',
                           nbits=2048,
                           radius=2,
                           bins=50):
    """
    Computes pairwise Tanimoto similarity for each method and plots histograms.
    """
    sns.set(style="whitegrid", context="talk")
    methods = df[method_col].unique()
    plt.figure(figsize=(9, 6))

    for method in methods:
        df_m = df[df[method_col] == method]
        smiles_list = []
        for mb in df_m[molblock_col].dropna().astype(str):
            mol = Chem.MolFromMolBlock(mb, removeHs=False, sanitize=False)
            if mol:
                smi = Chem.MolToSmiles(mol)
                if smi:
                    smiles_list.append(smi)

        mols = [Chem.MolFromSmiles(smi) for smi in smiles_list]
        fps = [
            rdMolDescriptors.GetMorganFingerprintAsBitVect(m, radius=radius, nBits=nbits)
            for m in mols if m is not None
        ]

        sims = [
            DataStructs.TanimotoSimilarity(fp1, fp2)
            for fp1, fp2 in combinations(fps, 2)
        ]

        plt.hist(sims, bins=bins, alpha=0.5, density=True, label=method, edgecolor='black')

    # plt.title("Pairwise Tanimoto Similarity Distributions", fontsize=16, weight='bold')
    plt.xlabel("Tanimoto Similarity", fontsize=13)
    plt.ylabel("Density", fontsize=13)
    plt.xlim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(title="Method", title_fontsize=12, fontsize=11)
    plt.tight_layout()
    plt.show()



def plot_box(df, col, title):
    sns.set(style="whitegrid", context="talk")

    plt.figure(figsize=(8, 6))
    sns.boxplot(
        data=df,
        x="method",
        y=col,
        palette="Set2",
        linewidth=2.0,     # Thicker box and whisker lines
        fliersize=6        # Larger outlier markers
    )

    # plt.title(title, fontsize=16, weight='bold')
    plt.xlabel("")
    # plt.ylabel('SA score', fontsize=13)
    plt.ylabel(col.replace('_', ' ').title(), fontsize=13)
    plt.xticks(fontsize=14) # Smaller method labels

    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()




def save_top_n(df, method, n=50, output_dir="output"):
    """
    Save the top-n molecules for a given method into an SDF and CSV in the same order.

    Parameters:
    - df: DataFrame containing all methods
    - method: one of the method names in df["method"]
    - n: how many top molecules to save
    - output_dir: directory where the .sdf and .csv will be written
    """
    os.makedirs(output_dir, exist_ok=True)

    # filter & drop rows missing required columns
    df_m = (
        df[df["method"] == method]
        .dropna(subset=[
            # "molblocks",
            "molblocks_post_opt",
            # "sims_surf_target_relax_optimal",
            "sims_pharm_target_relax_esp_aligned",
            "sims_surf_target_relax_esp_aligned"
        ]).copy()
    )

    # compute combined similarity
    df_m["total_similarity"] = (
        df_m["sims_pharm_target_relax_esp_aligned"] +
        df_m["sims_surf_target_relax_esp_aligned"]
        # df_m["sims_surf_target_relax_optimal"]
    )

    # sort and take top-n
    topn = df_m.sort_values("total_similarity", ascending=False).head(n).reset_index(drop=True)

    # prepare output writers/paths
    sdf_path = os.path.join(output_dir, f"top{n}_{method}.sdf")
    # sdf_path = os.path.join(output_dir, f"top{n}_{method}.sdf")

    csv_path = os.path.join(output_dir, f"top{n}_{method}.csv")
    writer = Chem.SDWriter(sdf_path)

    smiles_list = []
    # iterate in DataFrame order
    for idx, row in topn.iterrows():
        mb = row["molblocks_post_opt"]
        mol = Chem.MolFromMolBlock(mb, removeHs=False)
        if mol:
            writer.write(mol)
            smiles_list.append(Chem.MolToSmiles(mol))
        else:
            smiles_list.append(None)
    writer.close()

    # add SMILES column (preserves same order as SDF)
    topn = topn.assign(SMILES=smiles_list)

    # select & save CSV
    cols = [
        "method", "SMILES", "SA_scores",
        "sims_pharm_target_relax_esp_aligned",
        "sims_surf_target_relax_esp_aligned",
        "total_similarity", "graph_similarities"
    ]
    topn[cols].to_csv(csv_path, index=False)

    print(f"Saved {n} molecules for '{method}' to:\n  SDF: {sdf_path}\n  CSV: {csv_path}")


# Load your CSVs

if __name__ == "__main__":
    # NP
    # df_shepherd = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\shepherd_data\NP_analogues_2500\orig\sheperd_score_0_esp_align.csv")
    # df_interpolate = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\NP_analogues_2500\ref_0\interpolate_w_pharma_bonds_70_steps_36_80_esp_align.csv")
    # df_interpolate = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\NP_analogues_2500\ref_0_all_pharma\interpolate_w_pharma_bonds_70_steps_36_80_esp_align.csv")
    # df_merge = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\NP_analogues_2500\ref_0\merge_w_pharma_esp_align_36_80.csv")
    # df_merge = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\NP_analogues_2500\ref_0_all_pharma\merge_w_pharma_esp_align_36_80.csv")
    # Frag merge sampled atoms, replacment guidance
    # df_shepherd = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\shepherd_data\fragment_merging\samples_esp_align.csv")
    # df_interpolate = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\merge\merge_random_50_89_esp_align.csv")
    # df_interpolate = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\new_random_dist_1_aromatic_2_till95_esp_align.csv")
    # df_merge = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\merge\merge_sample_with_shepherd_pharma_esp_align.csv")

    # Frags random compare replacment to interpolate
    # df_shepherd = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\shepherd_data\fragment_merging\samples_esp_align.csv")
    # df_interpolate = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\inter_70_new_random_dist_1_aromatic_2_esp_align.csv")
    # df_merge = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\new_random_dist_1_aromatic_2_esp_align.csv")

    # Frags compare to shepherd
    # df_shepherd = pd.read_csv(
    #     r"C:\Users\ziv-admin\PycharmProjects\semla-flow\shepherd_data\fragment_merging\samples_esp_align.csv")
    # df_interpolate = pd.read_csv(r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\inter_70_sample_with_shepherd_pharma_esp_align.csv")
    # df_merge = pd.read_csv(
    #     r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging\merge\merge_sample_with_shepherd_pharma_esp_align.csv")


    # mpro
    df_interpolate = pd.read_csv(
        r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\mpro\inter_70.csv")
    df_merge = pd.read_csv(
        r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\mpro\replace.csv")

    # Add method labels
    # df_shepherd['method'] = 'ShEPhERD'
    df_interpolate['method'] = 'Integrate-interpolate'
    # df_interpolate['method'] = 'Replacement guidance random'
    df_merge['method'] = "Replacement-guidance"
    # df_merge['method'] = 'Replacement guidance\nfixed pharma'
    # df_merge['method'] = 'Frags_input'


    # Combine
    # df = pd.concat([df_shepherd, df_interpolate, df_merge], ignore_index=True)
    df = pd.concat([df_interpolate, df_merge], ignore_index=True)

    df_filtered = df[df['SA_scores'] < 4.5]

    # Print counts
    print(f"Total after SA < 4 filter: {len(df_filtered)}")
    for method in df_filtered['method'].unique():
        count = len(df_filtered[df_filtered['method'] == method])
        print(f"{method}: {count}")

    # Plotting function

    # Scatter plot: all
    # plot_similarity_opt_improved(df, '(All Samples)')

    # Scatter plot: SA filtered
    # plot_similarity_opt_improved(df_filtered, '(SA < 4.5)')

    # plot_graph_similarity_distribution(df_filtered)

    # Boxplot of SA scores
    # plot_box(df, "SA_scores", "SA Score by Method")
    # plot_box(df, "rmsds", "RMSD by Method")

    # compute_diversity_hist(df)
    # plot_pharmacophore_similarity_distribution(df_filtered)
    # save_top_n(df_filtered, 'Integrate-interpolate', n=2500,
    #            output_dir=r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\fragment_merging")
    for method in df['method'].unique():
        save_top_n(df_filtered, method, n=25, output_dir=r"C:\Users\ziv\Documents\FlowMol\ForLukas\mpro")
    # #
