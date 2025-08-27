import glob
import pandas as pd
import os
from semlaflow.eval.plot import plot_similarity_opt_improved, plot_box, save_top_n
# Path to directory containing all *_esp_align.csv files
base_dir = r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\Fragment_merging\full_frags"

# Find all CSV files matching the pattern
csv_files = glob.glob(os.path.join(base_dir, "molfrags_pair_*_esp_align.csv"))

import re

def simplify_method_name(filename):
    match = re.search(r"molfrags_pair_(\d+)", filename)
    return f"Pair {match.group(1)}" if match else filename


# Load them all and assign method from filename
dfs = []
for path in csv_files:
    df = pd.read_csv(path)
    short_name = simplify_method_name(os.path.basename(path))
    df["method"] = short_name
    dfs.append(df)

# Combine into one big DataFrame
df_all = pd.concat(dfs, ignore_index=True)

# Filter for reasonable SA
df_filtered = df_all[df_all["SA_scores"] < 4]

# Plot all
# plot_similarity_opt_improved(df_all, "(All samples)")
# plot_similarity_opt_improved(df_filtered, "(SA < 4)")

# Optional: SA or RMSD boxplots
plot_box(df_all, "SA_scores", "SA Score by Pair")
plot_box(df_all, "rmsds", "RMSD by Pair")

for method in df_filtered['method'].unique():
    save_top_n(df_filtered, method, n=50,
               output_dir=r"C:\Users\ziv-admin\PycharmProjects\semla-flow\predictions\Fragment_merging\full_frags\sorted")


