"""
Plotting functions for molecular evaluation and analysis.
Enhanced version with improved functionality, error handling, and documentation.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors, Draw
from rdkit.Chem.Draw import rdMolDraw2D
from itertools import combinations
import os
from typing import Optional, List, Tuple, Union


def setup_plotting_style():
    """Set up consistent plotting style across all functions."""
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'font.size': 12,
        'axes.titlesize': 16,
        'axes.labelsize': 13,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.titlesize': 18
    })


def validate_dataframe_columns(df: pd.DataFrame, required_cols: List[str], func_name: str) -> bool:
    """Validate that required columns exist in the dataframe."""
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ {func_name}: Missing columns: {missing_cols}")
        print(f"   Available columns: {list(df.columns)}")
        return False
    return True


def plot_sa_box(df: pd.DataFrame, sa_col: str = "SA_scores", method_col: str = "method",
                title: str = "SA Score Distribution by Method") -> None:
    """
    Plot box plot of SA scores by method.

    Args:
        df: DataFrame containing the data
        sa_col: Column name for SA scores
        method_col: Column name for method grouping
        title: Plot title
    """
    setup_plotting_style()

    if not validate_dataframe_columns(df, [sa_col], "plot_sa_box"):
        return

    # Handle single method case
    if method_col not in df.columns:
        print(f"⚠️ Method column '{method_col}' not found. Creating single-method plot.")
        df = df.copy()
        df[method_col] = "Single Method"

    plt.figure(figsize=(max(8, len(df[method_col].unique()) * 1.5), 6))

    # Create box plot
    sns.boxplot(data=df, x=method_col, y=sa_col, palette="Set2",
                linewidth=1.5, fliersize=4)

    # Add statistics
    for i, method in enumerate(df[method_col].unique()):
        method_data = df[df[method_col] == method][sa_col].dropna()
        if len(method_data) > 0:
            mean_val = method_data.mean()
            plt.text(i, mean_val, f'μ={mean_val:.2f}',
                    ha='center', va='bottom', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.ylabel("SA Score", fontsize=13)
    plt.xlabel("Method", fontsize=13)
    plt.title(title, fontsize=16, weight='bold', pad=20)
    plt.xticks(rotation=45 if len(df[method_col].unique()) > 3 else 0)
    plt.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add horizontal line at SA=4 (common threshold)
    plt.axhline(y=4, color='red', linestyle='--', alpha=0.7,
                label='SA=4 threshold')
    plt.legend()

    plt.tight_layout()
    plt.show()

    # Print summary statistics
    print(f"\n📊 SA Score Summary:")
    summary_stats = df.groupby(method_col)[sa_col].agg(['count', 'mean', 'std', 'median']).round(3)
    print(summary_stats)


def plot_rmsd_box(df: pd.DataFrame, rmsd_col: str = "rmsds", method_col: str = "method",
                  title: str = "RMSD Distribution by Method") -> None:
    """
    Plot box plot of RMSD values by method.

    Args:
        df: DataFrame containing the data
        rmsd_col: Column name for RMSD values
        method_col: Column name for method grouping
        title: Plot title
    """
    setup_plotting_style()

    if not validate_dataframe_columns(df, [rmsd_col], "plot_rmsd_box"):
        return

    # Handle single method case
    if method_col not in df.columns:
        print(f"⚠️ Method column '{method_col}' not found. Creating single-method plot.")
        df = df.copy()
        df[method_col] = "Single Method"

    plt.figure(figsize=(max(8, len(df[method_col].unique()) * 1.5), 6))

    # Create box plot
    sns.boxplot(data=df, x=method_col, y=rmsd_col, palette="viridis",
                linewidth=1.5, fliersize=4)

    # Add statistics
    for i, method in enumerate(df[method_col].unique()):
        method_data = df[df[method_col] == method][rmsd_col].dropna()
        if len(method_data) > 0:
            mean_val = method_data.mean()
            plt.text(i, mean_val, f'μ={mean_val:.2f}',
                    ha='center', va='bottom', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.ylabel("RMSD (Å)", fontsize=13)
    plt.xlabel("Method", fontsize=13)
    plt.title(title, fontsize=16, weight='bold', pad=20)
    plt.xticks(rotation=45 if len(df[method_col].unique()) > 3 else 0)
    plt.grid(True, linestyle='--', alpha=0.3, axis='y')

    plt.tight_layout()
    plt.show()

    # Print summary statistics
    print(f"\n📊 RMSD Summary:")
    summary_stats = df.groupby(method_col)[rmsd_col].agg(['count', 'mean', 'std', 'median']).round(3)
    print(summary_stats)


def plot_similarity_scatter(df: pd.DataFrame,
                          x_col: str = 'sims_surf_target_relax_esp_aligned',
                          y_col: str = 'sims_pharm_target_relax_esp_aligned',
                          method_col: str = 'method',
                          title: str = "Surface vs Pharmacophore Similarity") -> None:
    """
    Plot scatter plot of two similarity metrics, optionally grouped by method.

    Args:
        df: DataFrame containing the data
        x_col: Column name for x-axis similarity
        y_col: Column name for y-axis similarity
        method_col: Column name for method grouping
        title: Plot title
    """
    setup_plotting_style()

    if not validate_dataframe_columns(df, [x_col, y_col], "plot_similarity_scatter"):
        return

    # Clean data
    df_clean = df.dropna(subset=[x_col, y_col]).copy()

    if len(df_clean) == 0:
        print("❌ No valid data points found after removing NaN values.")
        return

    # Handle single method case
    if method_col not in df_clean.columns:
        print(f"⚠️ Method column '{method_col}' not found. Creating single-method plot.")
        df_clean[method_col] = "Single Method"

    methods = df_clean[method_col].unique()

    if len(methods) == 1:
        # Single method - simple scatter plot
        plt.figure(figsize=(8, 6))
        plt.scatter(df_clean[x_col], df_clean[y_col], alpha=0.6, s=50, color='steelblue')

        # Add trend line
        z = np.polyfit(df_clean[x_col], df_clean[y_col], 1)
        p = np.poly1d(z)
        plt.plot(df_clean[x_col], p(df_clean[x_col]), "r--", alpha=0.8,
                linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')

        plt.xlabel(x_col.replace('_', ' ').title(), fontsize=13)
        plt.ylabel(y_col.replace('_', ' ').title(), fontsize=13)
        plt.title(title, fontsize=16, weight='bold')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.legend()
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.show()

    else:
        # Multiple methods - faceted plot
        n_methods = len(methods)
        cols = min(3, n_methods)
        rows = (n_methods + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4),
                                sharex=True, sharey=True)
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()

        colors = sns.color_palette("husl", n_methods)

        for i, (method, color) in enumerate(zip(methods, colors)):
            if i >= len(axes):
                break

            ax = axes[i]
            subset = df_clean[df_clean[method_col] == method]

            # Scatter plot
            ax.scatter(subset[x_col], subset[y_col], alpha=0.6, s=30, color=color)

            # KDE contours
            if len(subset) > 10:
                try:
                    sns.kdeplot(data=subset, x=x_col, y=y_col, levels=3,
                              linewidths=1, alpha=0.4, color=color, ax=ax)
                except:
                    pass  # Skip KDE if it fails

            ax.set_title(f"{method} (n={len(subset)})", fontsize=12, weight='bold')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, linestyle='--', alpha=0.3)

        # Hide unused subplots
        for i in range(n_methods, len(axes)):
            axes[i].set_visible(False)

        # Set common labels
        fig.text(0.5, 0.02, x_col.replace('_', ' ').title(),
                ha='center', fontsize=13)
        fig.text(0.02, 0.5, y_col.replace('_', ' ').title(),
                va='center', rotation='vertical', fontsize=13)

        plt.suptitle(title, fontsize=16, weight='bold', y=0.98)
        plt.tight_layout(rect=[0.03, 0.03, 1, 0.95])
        plt.show()

    # Print correlation statistics
    print(f"\n📊 Correlation Analysis:")
    for method in methods:
        subset = df_clean[df_clean[method_col] == method]
        corr = subset[x_col].corr(subset[y_col])
        print(f"  {method}: r = {corr:.3f} (n = {len(subset)})")


def plot_graph_similarity_kde(df: pd.DataFrame, col: str = 'graph_similarities',
                             method_col: str = 'method',
                             title: str = "Graph Similarity Distribution") -> None:
    """
    Plot KDE of graph similarities, optionally grouped by method.

    Args:
        df: DataFrame containing the data
        col: Column name for graph similarities
        method_col: Column name for method grouping
        title: Plot title
    """
    setup_plotting_style()

    if not validate_dataframe_columns(df, [col], "plot_graph_similarity_kde"):
        return

    # Clean data
    df_clean = df.dropna(subset=[col]).copy()

    if len(df_clean) == 0:
        print("❌ No valid data points found after removing NaN values.")
        return

    plt.figure(figsize=(10, 6))

    # Handle single method case
    if method_col not in df_clean.columns:
        print(f"⚠️ Method column '{method_col}' not found. Creating single-method plot.")
        sns.kdeplot(data=df_clean[col], bw_adjust=0.5, fill=True, alpha=0.6,
                   linewidth=2, color='steelblue')

        # Add statistics
        mean_val = df_clean[col].mean()
        plt.axvline(mean_val, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {mean_val:.3f}')
    else:
        # Multiple methods
        sns.kdeplot(data=df_clean, x=col, hue=method_col, common_norm=False,
                   bw_adjust=0.5, fill=False, linewidth=2.5, palette="Set2")

        # Add mean lines for each method
        for method in df_clean[method_col].unique():
            subset = df_clean[df_clean[method_col] == method]
            mean_val = subset[col].mean()
            plt.axvline(mean_val, linestyle='--', alpha=0.7, linewidth=1.5,
                       label=f'{method} mean: {mean_val:.3f}')

    plt.xlabel("Graph Similarity", fontsize=13)
    plt.ylabel("Density", fontsize=13)
    plt.title(title, fontsize=16, weight='bold')
    plt.xlim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

    # Print summary statistics
    print(f"\n📊 Graph Similarity Summary:")
    if method_col in df_clean.columns:
        summary_stats = df_clean.groupby(method_col)[col].agg(['count', 'mean', 'std', 'median']).round(3)
        print(summary_stats)
    else:
        stats = df_clean[col].describe()
        print(stats)


def plot_pharm_similarity_kde(df: pd.DataFrame,
                             col: str = 'sims_pharm_target_relax_esp_aligned',
                             method_col: str = 'method',
                             title: str = "Pharmacophore Similarity Distribution") -> None:
    """
    Plot KDE of pharmacophore similarities, optionally grouped by method.

    Args:
        df: DataFrame containing the data
        col: Column name for pharmacophore similarities
        method_col: Column name for method grouping
        title: Plot title
    """
    setup_plotting_style()

    if not validate_dataframe_columns(df, [col], "plot_pharm_similarity_kde"):
        return

    # Clean data
    df_clean = df.dropna(subset=[col]).copy()

    if len(df_clean) == 0:
        print("❌ No valid data points found after removing NaN values.")
        return

    plt.figure(figsize=(10, 6))

    # Handle single method case
    if method_col not in df_clean.columns:
        print(f"⚠️ Method column '{method_col}' not found. Creating single-method plot.")
        sns.kdeplot(data=df_clean[col], bw_adjust=0.5, fill=True, alpha=0.6,
                   linewidth=2, color='green')

        # Add statistics
        mean_val = df_clean[col].mean()
        plt.axvline(mean_val, color='darkred', linestyle='--', linewidth=2,
                   label=f'Mean: {mean_val:.3f}')
    else:
        # Multiple methods
        sns.kdeplot(data=df_clean, x=col, hue=method_col, common_norm=False,
                   bw_adjust=0.5, fill=False, linewidth=2.5, palette="viridis")

        # Add mean lines for each method
        for method in df_clean[method_col].unique():
            subset = df_clean[df_clean[method_col] == method]
            mean_val = subset[col].mean()
            plt.axvline(mean_val, linestyle='--', alpha=0.7, linewidth=1.5,
                       label=f'{method} mean: {mean_val:.3f}')

    plt.xlabel("Pharmacophore Similarity", fontsize=13)
    plt.ylabel("Density", fontsize=13)
    plt.title(title, fontsize=16, weight='bold')
    plt.xlim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

    # Print summary statistics
    print(f"\n📊 Pharmacophore Similarity Summary:")
    if method_col in df_clean.columns:
        summary_stats = df_clean.groupby(method_col)[col].agg(['count', 'mean', 'std', 'median']).round(3)
        print(summary_stats)
    else:
        stats = df_clean[col].describe()
        print(stats)


def plot_diversity_hist(df: pd.DataFrame,
                       molblock_col: str = 'molblocks',
                       method_col: str = 'method',
                       radius: int = 2,
                       nbits: int = 2048,
                       bins: int = 50,
                       title: str = "Molecular Diversity Distribution") -> None:
    """
    Plot histogram of molecular diversity (Tanimoto similarities).

    Args:
        df: DataFrame containing the data
        molblock_col: Column name for molecular blocks
        method_col: Column name for method grouping
        radius: Morgan fingerprint radius
        nbits: Number of bits in fingerprint
        bins: Number of histogram bins
        title: Plot title
    """
    setup_plotting_style()

    if not validate_dataframe_columns(df, [molblock_col], "plot_diversity_hist"):
        return

    plt.figure(figsize=(10, 6))

    # Handle single method case
    if method_col not in df.columns:
        print(f"⚠️ Method column '{method_col}' not found. Computing diversity for all molecules.")
        methods = ["All molecules"]
        df = df.copy()
        df[method_col] = "All molecules"
    else:
        methods = df[method_col].unique()

    colors = sns.color_palette("Set2", len(methods))

    all_similarities = {}

    for method, color in zip(methods, colors):
        subset = df[df[method_col] == method] if method != "All molecules" else df

        # Extract molecules from molblocks
        mols = []
        processed_count = 0
        failed_count = 0

        for mb in subset[molblock_col].dropna().astype(str):
            try:
                mol = Chem.MolFromMolBlock(mb, sanitize=True, removeHs=False)
                if mol is not None:
                    # Try to sanitize
                    Chem.SanitizeMol(mol)
                    mols.append(mol)
                    processed_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                failed_count += 1
                continue

        print(f"📊 {method}: {processed_count} molecules processed, {failed_count} failed")

        if len(mols) < 2:
            print(f"⚠️ {method}: Not enough valid molecules for diversity analysis (need ≥2)")
            continue

        # Compute fingerprints and similarities
        try:
            fps = [rdMolDescriptors.GetMorganFingerprintAsBitVect(m, radius=radius, nBits=nbits)
                   for m in mols]
            sims = [DataStructs.TanimotoSimilarity(fp1, fp2)
                    for fp1, fp2 in combinations(fps, 2)]

            if sims:
                all_similarities[method] = sims
                plt.hist(sims, bins=bins, alpha=0.6, density=True,
                        label=f'{method} (n_pairs={len(sims)})',
                        edgecolor='black', linewidth=0.5, color=color)

                # Add mean line
                mean_sim = np.mean(sims)
                plt.axvline(mean_sim, color=color, linestyle='--', linewidth=2,
                           alpha=0.8)

        except Exception as e:
            print(f"❌ Error computing similarities for {method}: {e}")
            continue

    if not all_similarities:
        print("❌ No valid similarity data computed for any method.")
        return

    plt.xlabel("Tanimoto Similarity", fontsize=13)
    plt.ylabel("Density", fontsize=13)
    plt.title(title, fontsize=16, weight='bold')
    plt.xlim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(title="Method", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

    # Print diversity statistics
    print(f"\n📊 Diversity Statistics:")
    for method, sims in all_similarities.items():
        print(f"  {method}:")
        print(f"    Mean similarity: {np.mean(sims):.3f}")
        print(f"    Std similarity: {np.std(sims):.3f}")
        print(f"    Median similarity: {np.median(sims):.3f}")
        print(f"    Min similarity: {np.min(sims):.3f}")
        print(f"    Max similarity: {np.max(sims):.3f}")
        print(f"    Number of pairs: {len(sims)}")


def save_top_n(df: pd.DataFrame,
               n: int = 50,
               output_dir: str = "output",
               filename_prefix: str = "top",
               molblock_col: str = "molblocks_post_opt",
               ranking_strategy: str = "similarity_sum") -> Tuple[Optional[str], Optional[str]]:
    """
    Save the top-n molecules into an SDF and CSV.

    Args:
        df: DataFrame containing molecules
        n: Number of top molecules to save
        output_dir: Directory where files will be written
        filename_prefix: Prefix for output files
        molblock_col: Column name for molecular blocks
        ranking_strategy: Strategy for ranking ('similarity_sum', 'sa_score', 'custom')

    Returns:
        Tuple of (sdf_path, csv_path) or (None, None) if failed
    """
    try:
        os.makedirs(output_dir, exist_ok=True)

        # Validate required columns
        if not validate_dataframe_columns(df, [molblock_col], "save_top_n"):
            return None, None

        # Find similarity columns
        similarity_cols = [col for col in df.columns if 'sim' in col.lower()]

        # Determine ranking strategy
        if ranking_strategy == "similarity_sum" and similarity_cols:
            # Use first 2 similarity metrics
            score_cols = similarity_cols[:2]
            available_score_cols = [col for col in score_cols if col in df.columns]

            if available_score_cols:
                df_filtered = df.dropna(subset=[molblock_col] + available_score_cols).copy()
                df_filtered["ranking_score"] = df_filtered[available_score_cols].sum(axis=1)
                sort_ascending = False
                ranking_description = f"Sum of {', '.join(available_score_cols)}"
            else:
                print("❌ No valid similarity columns found for ranking")
                return None, None

        elif ranking_strategy == "sa_score" and 'SA_scores' in df.columns:
            df_filtered = df.dropna(subset=[molblock_col, 'SA_scores']).copy()
            df_filtered["ranking_score"] = df_filtered['SA_scores']
            sort_ascending = True  # Lower SA is better
            ranking_description = "SA Score (lower is better)"

        else:
            print(f"❌ Ranking strategy '{ranking_strategy}' not available with current data")
            print(f"   Available similarity columns: {similarity_cols}")
            print(f"   SA_scores available: {'SA_scores' in df.columns}")
            return None, None

        if len(df_filtered) == 0:
            print("❌ No valid molecules found after filtering")
            return None, None

        # Sort and take top-n
        topn = df_filtered.sort_values("ranking_score", ascending=sort_ascending).head(n).reset_index(drop=True)

        print(f"📊 Ranking by: {ranking_description}")
        print(f"📊 Selected {len(topn)} molecules from {len(df_filtered)} valid molecules")

        # Prepare output paths
        sdf_path = os.path.join(output_dir, f"{filename_prefix}{n}.sdf")
        csv_path = os.path.join(output_dir, f"{filename_prefix}{n}.csv")

        # Write SDF
        writer = Chem.SDWriter(sdf_path)
        smiles_list = []
        successful_writes = 0

        for idx, row in topn.iterrows():
            try:
                mb = row[molblock_col]
                mol = Chem.MolFromMolBlock(str(mb), removeHs=False)
                if mol is not None:
                    # Add properties to molecule
                    mol.SetProp("OriginalIndex", str(row.name if hasattr(row, 'name') else idx))
                    mol.SetProp("RankingScore", f"{row['ranking_score']:.4f}")

                    writer.write(mol)
                    smiles_list.append(Chem.MolToSmiles(mol))
                    successful_writes += 1
                else:
                    smiles_list.append(None)
                    print(f"⚠️ Could not parse molecule at index {idx}")
            except Exception as e:
                print(f"❌ Error processing molecule {idx}: {e}")
                smiles_list.append(None)

        writer.close()
        print(f"✅ Successfully wrote {successful_writes}/{len(topn)} molecules to SDF")

        # Add SMILES and save CSV
        topn = topn.assign(SMILES=smiles_list)

        # Select columns for CSV (prioritize important ones)
        csv_cols = ["SMILES", "ranking_score"]
        optional_cols = ["SA_scores"] + similarity_cols + ["method", "source_file"]

        for col in optional_cols:
            if col in topn.columns and col not in csv_cols:
                csv_cols.append(col)

        # Save CSV with available columns
        available_csv_cols = [col for col in csv_cols if col in topn.columns]
        topn[available_csv_cols].to_csv(csv_path, index=False)

        print(f"✅ Saved top {n} molecules:")
        print(f"   📄 SDF: {sdf_path}")
        print(f"   📄 CSV: {csv_path}")
        print(f"   📊 Ranking score range: {topn['ranking_score'].min():.4f} - {topn['ranking_score'].max():.4f}")

        return sdf_path, csv_path

    except Exception as e:
        print(f"❌ Error in save_top_n: {e}")
        return None, None


# Additional utility functions

def plot_summary_dashboard(df: pd.DataFrame,
                         sa_col: str = "SA_scores",
                         similarity_cols: Optional[List[str]] = None,
                         method_col: str = "method") -> None:
    """
    Create a summary dashboard with multiple plots.

    Args:
        df: DataFrame containing the data
        sa_col: Column name for SA scores
        similarity_cols: List of similarity column names
        method_col: Column name for method grouping
    """
    setup_plotting_style()

    if similarity_cols is None:
        similarity_cols = [col for col in df.columns if 'sim' in col.lower()][:2]

    # Create subplot layout
    fig = plt.figure(figsize=(16, 12))

    # SA score distribution
    if sa_col in df.columns:
        plt.subplot(2, 3, 1)
        if method_col in df.columns:
            sns.boxplot(data=df, x=method_col, y=sa_col, palette="Set2")
            plt.xticks(rotation=45)
        else:
            sns.histplot(data=df, x=sa_col, kde=True, alpha=0.7)
        plt.title("SA Score Distribution")
        plt.grid(True, alpha=0.3)

    # Similarity distributions
    for i, sim_col in enumerate(similarity_cols[:2]):
        if sim_col in df.columns:
            plt.subplot(2, 3, i + 2)
            if method_col in df.columns:
                sns.kdeplot(data=df, x=sim_col, hue=method_col, common_norm=False)
            else:
                sns.histplot(data=df, x=sim_col, kde=True, alpha=0.7)
            plt.title(f"{sim_col.replace('_', ' ').title()}")
            plt.xlim(0, 1)
            plt.grid(True, alpha=0.3)

    # Similarity correlation
    if len(similarity_cols) >= 2:
        plt.subplot(2, 3, 4)
        df_clean = df.dropna(subset=similarity_cols[:2])
        if method_col in df.columns:
            for method in df_clean[method_col].unique():
                subset = df_clean[df_clean[method_col] == method]
                plt.scatter(subset[similarity_cols[0]], subset[similarity_cols[1]],
                           alpha=0.6, label=method, s=30)
            plt.legend()
        else:
            plt.scatter(df_clean[similarity_cols[0]], df_clean[similarity_cols[1]],
                       alpha=0.6, s=30)
        plt.xlabel(similarity_cols[0].replace('_', ' ').title())
        plt.ylabel(similarity_cols[1].replace('_', ' ').title())
        plt.title("Similarity Correlation")
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)

    # Molecular count by method
    if method_col in df.columns:
        plt.subplot(2, 3, 5)
        method_counts = df[method_col].value_counts()
        plt.bar(range(len(method_counts)), method_counts.values, color='skyblue')
        plt.xticks(range(len(method_counts)), method_counts.index, rotation=45)
        plt.title("Molecule Count by Method")
        plt.ylabel("Count")
        plt.grid(True, alpha=0.3)

    # Data quality summary
    plt.subplot(2, 3, 6)
    quality_data = []
    quality_labels = []

    # Check for missing data in key columns
    key_cols = [sa_col] + similarity_cols[:2]
    for col in key_cols:
        if col in df.columns:
            valid_count = df[col].notna().sum()
            total_count = len(df)
            quality_data.append(valid_count / total_count * 100)
            quality_labels.append(col.replace('_', ' ').title())

    if quality_data:
        plt.bar(range(len(quality_data)), quality_data, color='lightgreen')
        plt.xticks(range(len(quality_data)), quality_labels, rotation=45)
        plt.title("Data Completeness (%)")
        plt.ylabel("% Valid Data")
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Print summary statistics
    print(f"\n📊 Dataset Summary:")
    print(f"   Total molecules: {len(df)}")
    if method_col in df.columns:
        print(f"   Methods: {list(df[method_col].unique())}")
        print(f"   Molecules per method:")
        for method, count in df[method_col].value_counts().items():
            print(f"     {method}: {count}")


def create_publication_figure(df: pd.DataFrame,
                            x_col: str,
                            y_col: str,
                            method_col: str = "method",
                            title: str = "",
                            figsize: Tuple[int, int] = (8, 6),
                            save_path: Optional[str] = None) -> None:
    """
    Create a publication-ready figure with high-quality formatting.

    Args:
        df: DataFrame containing the data
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        method_col: Column name for method grouping
        title: Figure title
        figsize: Figure size as (width, height)
        save_path: Path to save the figure (optional)
    """
    # Set publication style
    plt.style.use('default')
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 16,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
        'mathtext.default': 'regular',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--'
    })

    fig, ax = plt.subplots(figsize=figsize, dpi=300)

    # Clean data
    df_clean = df.dropna(subset=[x_col, y_col])

    if method_col in df_clean.columns:
        methods = df_clean[method_col].unique()
        colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))

        for method, color in zip(methods, colors):
            subset = df_clean[df_clean[method_col] == method]
            ax.scatter(subset[x_col], subset[y_col],
                      alpha=0.7, s=50, color=color,
                      label=method, edgecolors='white', linewidth=0.5)
    else:
        ax.scatter(df_clean[x_col], df_clean[y_col],
                  alpha=0.7, s=50, color='steelblue',
                  edgecolors='white', linewidth=0.5)

    # Formatting
    ax.set_xlabel(x_col.replace('_', ' ').title(), fontsize=12)
    ax.set_ylabel(y_col.replace('_', ' ').title(), fontsize=12)

    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    if method_col in df_clean.columns and len(methods) > 1:
        ax.legend(frameon=True, fancybox=True, shadow=True,
                 bbox_to_anchor=(1.05, 1), loc='upper left')

    # Set limits if dealing with similarities
    if 'sim' in x_col.lower() or x_col.lower().endswith('similarity'):
        ax.set_xlim(0, 1)
    if 'sim' in y_col.lower() or y_col.lower().endswith('similarity'):
        ax.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"✅ Figure saved to: {save_path}")

    plt.show()


def validate_molecular_data(df: pd.DataFrame,
                          molblock_col: str = "molblocks_post_opt") -> pd.DataFrame:
    """
    Validate and clean molecular data, returning a report.

    Args:
        df: DataFrame containing molecular data
        molblock_col: Column name for molecular blocks

    Returns:
        DataFrame with validation results
    """
    print("🔍 Validating molecular data...")

    if molblock_col not in df.columns:
        print(f"❌ Molecular block column '{molblock_col}' not found")
        return pd.DataFrame()

    validation_results = []

    for idx, row in df.iterrows():
        result = {
            'index': idx,
            'has_molblock': pd.notna(row[molblock_col]),
            'molblock_length': len(str(row[molblock_col])) if pd.notna(row[molblock_col]) else 0,
            'rdkit_parseable': False,
            'sanitizable': False,
            'num_atoms': 0,
            'num_bonds': 0,
            'has_coords': False,
            'smiles_valid': False,
            'smiles': None
        }

        if result['has_molblock']:
            try:
                # Try to parse with RDKit
                mol = Chem.MolFromMolBlock(str(row[molblock_col]), sanitize=False, removeHs=False)
                if mol is not None:
                    result['rdkit_parseable'] = True
                    result['num_atoms'] = mol.GetNumAtoms()
                    result['num_bonds'] = mol.GetNumBonds()

                    # Check if it has coordinates
                    if mol.GetNumConformers() > 0:
                        result['has_coords'] = True

                    # Try to sanitize
                    try:
                        Chem.SanitizeMol(mol)
                        result['sanitizable'] = True

                        # Try to generate SMILES
                        try:
                            smiles = Chem.MolToSmiles(mol)
                            if smiles:
                                result['smiles_valid'] = True
                                result['smiles'] = smiles
                        except:
                            pass
                    except:
                        pass
            except Exception as e:
                pass

        validation_results.append(result)

    validation_df = pd.DataFrame(validation_results)

    # Print summary
    total_mols = len(validation_df)
    valid_molblocks = validation_df['has_molblock'].sum()
    parseable = validation_df['rdkit_parseable'].sum()
    sanitizable = validation_df['sanitizable'].sum()
    with_coords = validation_df['has_coords'].sum()
    valid_smiles = validation_df['smiles_valid'].sum()

    print(f"\n📊 Molecular Data Validation Results:")
    print(f"   Total entries: {total_mols}")
    print(f"   Has molblock: {valid_molblocks} ({valid_molblocks/total_mols*100:.1f}%)")
    print(f"   RDKit parseable: {parseable} ({parseable/total_mols*100:.1f}%)")
    print(f"   Sanitizable: {sanitizable} ({sanitizable/total_mols*100:.1f}%)")
    print(f"   Has coordinates: {with_coords} ({with_coords/total_mols*100:.1f}%)")
    print(f"   Valid SMILES: {valid_smiles} ({valid_smiles/total_mols*100:.1f}%)")

    if sanitizable < total_mols * 0.8:
        print("⚠️  Warning: Less than 80% of molecules are sanitizable")

    return validation_df


def export_analysis_report(df: pd.DataFrame,
                         output_dir: str = "analysis_report",
                         include_plots: bool = True) -> str:
    """
    Generate a comprehensive analysis report.

    Args:
        df: DataFrame containing the data
        output_dir: Directory to save the report
        include_plots: Whether to include plots in the report

    Returns:
        Path to the generated report directory
    """
    os.makedirs(output_dir, exist_ok=True)

    report_file = os.path.join(output_dir, "analysis_report.md")

    with open(report_file, 'w') as f:
        f.write("# Molecular Analysis Report\n\n")
        f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Dataset overview
        f.write("## Dataset Overview\n\n")
        f.write(f"- Total molecules: {len(df)}\n")
        f.write(f"- Columns: {len(df.columns)}\n")

        if 'method' in df.columns:
            method_counts = df['method'].value_counts()
            f.write(f"- Methods: {list(method_counts.index)}\n")
            f.write("- Molecules per method:\n")
            for method, count in method_counts.items():
                f.write(f"  - {method}: {count}\n")

        f.write("\n")

        # Data quality
        f.write("## Data Quality\n\n")
        missing_data = df.isnull().sum()
        if missing_data.sum() > 0:
            f.write("Missing data by column:\n")
            for col, missing in missing_data[missing_data > 0].items():
                pct = missing / len(df) * 100
                f.write(f"- {col}: {missing} ({pct:.1f}%)\n")
        else:
            f.write("No missing data found.\n")

        f.write("\n")

        # Statistical summary
        f.write("## Statistical Summary\n\n")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            f.write("```\n")
            f.write(df[numeric_cols].describe().to_string())
            f.write("\n```\n\n")

        # Similarity analysis
        similarity_cols = [col for col in df.columns if 'sim' in col.lower()]
        if similarity_cols:
            f.write("## Similarity Analysis\n\n")
            for col in similarity_cols:
                if col in df.columns:
                    valid_data = df[col].dropna()
                    if len(valid_data) > 0:
                        f.write(f"### {col.replace('_', ' ').title()}\n")
                        f.write(f"- Mean: {valid_data.mean():.3f}\n")
                        f.write(f"- Median: {valid_data.median():.3f}\n")
                        f.write(f"- Std: {valid_data.std():.3f}\n")
                        f.write(f"- Range: {valid_data.min():.3f} - {valid_data.max():.3f}\n\n")

        # SA Score analysis
        if 'SA_scores' in df.columns:
            f.write("## SA Score Analysis\n\n")
            sa_data = df['SA_scores'].dropna()
            f.write(f"- Mean SA Score: {sa_data.mean():.3f}\n")
            f.write(f"- Median SA Score: {sa_data.median():.3f}\n")
            f.write(f"- Molecules with SA < 4.0: {(sa_data < 4.0).sum()} ({(sa_data < 4.0).sum()/len(sa_data)*100:.1f}%)\n")
            f.write(f"- Molecules with SA < 3.0: {(sa_data < 3.0).sum()} ({(sa_data < 3.0).sum()/len(sa_data)*100:.1f}%)\n\n")

    print(f"✅ Analysis report saved to: {report_file}")

    # Generate plots if requested
    if include_plots:
        plots_dir = os.path.join(output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # Generate and save key plots
        if 'SA_scores' in df.columns:
            plt.figure(figsize=(8, 6))
            df['SA_scores'].hist(bins=30, alpha=0.7, edgecolor='black')
            plt.xlabel('SA Score')
            plt.ylabel('Count')
            plt.title('SA Score Distribution')
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(plots_dir, "sa_score_distribution.png"),
                       dpi=300, bbox_inches='tight')
            plt.close()

        # Save similarity distributions
        for i, col in enumerate(similarity_cols[:3]):
            if col in df.columns:
                plt.figure(figsize=(8, 6))
                df[col].dropna().hist(bins=30, alpha=0.7, edgecolor='black')
                plt.xlabel(col.replace('_', ' ').title())
                plt.ylabel('Count')
                plt.title(f'{col.replace("_", " ").title()} Distribution')
                plt.grid(True, alpha=0.3)
                plt.savefig(os.path.join(plots_dir, f"{col}_distribution.png"),
                           dpi=300, bbox_inches='tight')
                plt.close()

        print(f"✅ Plots saved to: {plots_dir}")

    return output_dir