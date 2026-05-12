#!/usr/bin/env python
# coding: utf-8

# In[ ]:


## Taking the proteostasis plots and barcharts in their refined states for final figure generation


# In[57]:


### Young ###

output_file_destination = r"G:\Knock-in_Brain\Young_Mice_DIA\Young_Mice_DIA_V6.3"
age="Young"
#group_dict = {'Female':'FB', 'Male':'MB', 'Membrane':'BM','Cytosol':'BC','All':'B','Female_Mem':'FBM','Female_Cyto':'FBC','Male_Mem':'MBM','Male_Cyto':'MBC'}
group_dict = {'All':'B','Female_Mem':'FBM','Female_Cyto':'FBC','Male_Mem':'MBM','Male_Cyto':'MBC'}
#group_dict = {'Cytosol':'BC'}


# In[52]:


#### Old ####

#output_file_destination = r"E:\Old_Mice_KI\V6.3 Old Data Analysis"
output_file_destination = r"G:\Knock-in_Brain\V6.3 Old Data Analysis"
age="Old"
#group_dict = {'Female':'FB', 'Male':'MB', 'Membrane':'BM','Cytosol':'BC','All':'B','Female_Mem':'FBM','Female_Cyto':'FBC','Male_Mem':'MBM','Male_Cyto':'MBC'}
group_dict = {'All':'B','Female_Mem':'FBM','Female_Cyto':'FBC','Male_Mem':'MBM','Male_Cyto':'MBC'}
#group_dict = {'Cytosol':'BC'}


# In[58]:


### Genotype Specific Boxplots ###

import os
import textwrap
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

def mito_markers_bar(
    group_list,
    mapping_csv_path,
    label,
    stat_test="wilcoxon",
):
    def compact_label(text, wrap_width=28, max_chars=52):
        short = textwrap.shorten(str(text), width=max_chars, placeholder="...")
        return textwrap.fill(short, width=wrap_width)

    FC_CUTOFF = 0.07 
    SIG_RED = "#ff0000"
    SIG_LW = 2.2
    UNSHARED_GREEN = "#1ac938" 

    # 1. Load and clean mapping file
    mapping_df_all = pd.read_csv(mapping_csv_path, encoding="cp1252")
    mapping_df_all["Accession"] = mapping_df_all["Accession"].astype(str).str.strip()
    # Remove any potential duplicates in the mapping file itself
    mapping_df_all = mapping_df_all.drop_duplicates(subset=["Accession", "Category", "Figure"])

    if "Figure" in mapping_df_all.columns:
        figure_entries = mapping_df_all["Figure"].dropna().unique()
    else:
        mapping_df_all["Figure"] = label
        figure_entries = [label]

    folder_path = os.path.join(output_file_destination, "All_Genotype_Fold_Changes")
    save_dir = os.path.join(output_file_destination, "V4 Figure Gen")
    os.makedirs(save_dir, exist_ok=True)

    stats_collector = []

    for fig_name in figure_entries:
        mapping_df = mapping_df_all[mapping_df_all["Figure"] == fig_name].copy()
        
        all_data = []
        for grouping in group_list:
            if grouping in ["Male", "Female", "All"]: continue
            file_path = os.path.join(folder_path, f"{grouping}_All_genotype_Fold_changes.csv")
            if not os.path.exists(file_path): continue
            
            data_df = pd.read_csv(file_path)
            data_df["Accession"] = data_df["Accession"].astype(str).str.strip()
            
            # Merge and immediately drop duplicates to prevent count inflation
            subset = pd.merge(data_df, mapping_df, on="Accession", how="inner")
            subset = subset.drop_duplicates(subset=["Accession", "Category"])
            
            subset["Analysis_Group"] = grouping
            melted = subset.melt(
                id_vars=["Accession", "Category", "Analysis_Group"],
                value_vars=["E2vE3_Fold_change", "E4vE3_Fold_change"],
                var_name="Genotype_Comparison", value_name="Fold_Change",
            )
            melted["Genotype_Comparison"] = melted["Genotype_Comparison"].replace(
                {"E2vE3_Fold_change": "E2vE3", "E4vE3_Fold_change": "E4vE3"}
            )
            all_data.append(melted)

        if not all_data: continue
        full_plot_df = pd.concat(all_data, ignore_index=True).dropna(subset=["Fold_Change"])
        
        # Define Sex and Fraction for proper grouping
        full_plot_df["Sex"] = full_plot_df["Analysis_Group"].apply(
            lambda x: "Male" if "Male" in str(x) else ("Female" if "Female" in str(x) else "Unknown")
        )
        full_plot_df["Fraction"] = full_plot_df["Analysis_Group"].apply(
            lambda x: "Cytosol" if "Cyto" in str(x) else ("Membrane" if "Mem" in str(x) else "Unknown")
        )
        
        # A protein is "Shared" if it appears in both Male and Female for the SAME fraction and comparison
        full_plot_df["Is_Shared"] = full_plot_df.groupby(["Accession", "Genotype_Comparison", "Fraction"])["Sex"].transform("nunique") > 1

        # Iterate by Fraction and Comparison to create separate plots
        for fraction in full_plot_df["Fraction"].unique():
            if fraction == "Unknown": continue
            
            for comparison in ["E2vE3", "E4vE3"]:
                group_df = full_plot_df[(full_plot_df["Genotype_Comparison"] == comparison) & 
                                       (full_plot_df["Fraction"] == fraction)].copy()
                if group_df.empty: continue

                # FINAL safeguard: Ensure no protein is counted twice in the same box
                group_df = group_df.drop_duplicates(subset=["Accession", "Category", "Sex"])

                counts = group_df.groupby("Category")["Accession"].nunique()
                valid_cats = counts[counts >= 2].index.tolist()
                group_df = group_df[group_df["Category"].isin(valid_cats)]
                if group_df.empty: continue

                raw_cates = sorted(valid_cats)
                cat_sex_counts = group_df.groupby(["Category", "Sex"])["Accession"].nunique().unstack(fill_value=0)
                
                plot_labels = []
                for cat in raw_cates:
                    n_f = cat_sex_counts.loc[cat, "Female"] if "Female" in cat_sex_counts.columns else 0
                    n_m = cat_sex_counts.loc[cat, "Male"] if "Male" in cat_sex_counts.columns else 0
                    plot_labels.append(f"{compact_label(cat)}\n(F:{n_f}/M:{n_m})")

                cat_map = dict(zip(raw_cates, plot_labels))
                group_df["Category_Label"] = group_df["Category"].map(cat_map)
                group_df["Hue_Group"] = group_df["Sex"] + "_" + group_df["Genotype_Comparison"]
                
                present_hues = [h for h in [f"Female_{comparison}", f"Male_{comparison}"] if h in group_df["Hue_Group"].unique()]
                palette = {f"Female_{comparison}": "#1f77b4" if comparison == "E2vE3" else "#ff7f0e",
                           f"Male_{comparison}": "#6baed6" if comparison == "E2vE3" else "#fdae6b"}

                fig_height = 2.4 + (len(plot_labels) * 0.72)
                fig, ax = plt.subplots(figsize=(13.5, fig_height))

                # Standard formatting
                ax.axvspan(-FC_CUTOFF, FC_CUTOFF, color="gray", alpha=0.10)
                ax.axvline(0, color="#7a7a7a", linestyle="--", linewidth=0.9, alpha=0.7)
                
                sns.boxplot(data=group_df, y="Category_Label", x="Fold_Change", hue="Hue_Group",
                            hue_order=present_hues, order=plot_labels, palette=palette, width=0.7, 
                            showfliers=False, boxprops=dict(edgecolor="black", linewidth=0.4), ax=ax)

                # Robust Coordinate-Based Highlighting
                box_patches = [p for p in ax.patches if isinstance(p, PathPatch)]
                box_patches.sort(key=lambda p: (round(p.get_path().vertices[:, 1].mean(), 2), p.get_path().vertices[:, 1].mean()))

                plot_grid = []
                for label_val in plot_labels:
                    for h_name in present_hues:
                        plot_grid.append((label_val, h_name))

                for (label_val, h_name), p_patch in zip(plot_grid, box_patches):
                    orig_cat = [k for k, v in cat_map.items() if v == label_val][0]
                    box_data = group_df[(group_df["Category"] == orig_cat) & (group_df["Hue_Group"] == h_name)]["Fold_Change"].dropna()
                    
                    if not box_data.empty:
                        med = box_data.median()
                        if stat_test == "wilcoxon" and len(box_data) >= 3:
                            _, pval = stats.wilcoxon(box_data)
                #        else:
                #            pval = stats.ttest_1samp(box_data, 0)[1] if len(box_data) >= 2 else 1.0
                        
                        # Add to collector (using UNIQUE protein counts)
                        stats_collector.append({
                            "Figure_Group": fig_name, "Fraction": fraction, "Sex": h_name.split('_')[0],
                            "Ontology": orig_cat, "Comparison": comparison, 
                            "Median_Log2FC": med, "P_Value": pval, "Protein_Count": len(box_data)
                        })

                        if pval < 0.05 and abs(med) > FC_CUTOFF:
                            p_patch.set_edgecolor(SIG_RED); p_patch.set_linewidth(SIG_LW); p_patch.set_zorder(10)
                        
                        fc = list(p_patch.get_facecolor()); fc[3] = 0.5; p_patch.set_facecolor(fc)

                # Stripplot and Legend
                sns.stripplot(data=group_df[group_df["Is_Shared"]], y="Category_Label", x="Fold_Change", 
                              hue="Hue_Group", hue_order=present_hues, order=plot_labels, dodge=True, 
                              jitter=0.18, size=4.8, alpha=0.8, palette=palette, linewidth=0.3, 
                              edgecolor="black", legend=False, ax=ax)

                unshared = group_df[~group_df["Is_Shared"]]
                if not unshared.empty:
                    sns.stripplot(data=unshared, y="Category_Label", x="Fold_Change", hue="Hue_Group",
                                  hue_order=present_hues, order=plot_labels, palette={h: UNSHARED_GREEN for h in present_hues},
                                  dodge=True, jitter=0.18, size=5.5, marker="D", linewidth=0.6,
                                   alpha=0.95, legend=False, ax=ax)

                # Titles & Saving
                ax.set_title(f"{age} | {fig_name} | {fraction} | {comparison}", fontsize=13)
                ax.set_xlabel("Fold Change (log2)", fontsize=11)
                #ax.set_xlim(-1.0, 1.0)
                
                leg_handles, leg_labels = ax.get_legend_handles_labels()
                unshared_legend = Line2D([0], [0], marker="D", color="w", markerfacecolor=UNSHARED_GREEN,
                                         markeredgecolor="#f5f5f5", markeredgewidth=1.0, markersize=9,
                                         linestyle="None", label="Unshared proteins")
                ax.legend(handles=list(leg_handles) + [unshared_legend], 
                          labels=list(leg_labels) + ["Unshared proteins"],
                          loc="upper left", bbox_to_anchor=(1, 1), fontsize=10, frameon=True)

                plt.tight_layout(rect=[0.06, 0.03, 0.88, 0.98])
                plt.savefig(os.path.join(save_dir, f"Trial_{fig_name}_{fraction}_{comparison}.png"), dpi=300, bbox_inches="tight")
                plt.show()  
                plt.close()

    # Save unique statistics
    if stats_collector:
        stats_df = pd.DataFrame(stats_collector).drop_duplicates()
        stats_df.to_csv(os.path.join(save_dir, f"{label}_Consolidated_Statistics.csv"), index=False)



group_dict = ["Female_Cyto", "Male_Cyto","Female_Mem","Male_Mem"]
categories = ["V2 Paper proteins"]
label = "V2 Paper proteins"

# =============================================================================
# run
# =============================================================================
for label in categories:
    mapping_csv = rf"G:\Knock-in_Brain\Old_Mice\old KI ApoE\Figure_Generation\{label}.csv"
    mito_markers_bar(
        group_dict,
        mapping_csv,
        label,
        #apply_bh_correction=False,
        #shared_only=False,
        stat_test="wilcoxon",
    )


# In[34]:


## Male and Female combined Proteostasis Plots ##

import os
import re
import textwrap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

def _clean_filename(s: str) -> str:
    return "".join(x for x in str(s) if x.isalnum() or x in "._- ")

def _ensure_term_description(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "term description" not in out.columns and "Category" in out.columns:
        out = out.rename(columns={"Category": "term description"})
    if "term description" not in out.columns:
        raise ValueError("Mapping needs 'term description' or 'Category' for ontology labels.")
    return out

def cate_plot_Quadrants(
    input_df: pd.DataFrame,
    *,
    comparison: str,
    grouping: str,
    category: str,
    figure_name: str,
    color_map: dict,
    threshold: float = 0.07,
    age: str | None = None,
    shared_toggle: bool = False,
    output_file_destination: str | None = None,
    min_abundance_n: int = 3,
    min_rate_n_all: int = 3,
) -> None:
    """
    Plots Median Abundance vs Median Rate using ONLY the "All with rate" logic,
    combining male + female in one plot with sex-specific markers.
    """
    df_all = input_df.copy()
    abundance_col = f"{comparison}_Fold_change"
    rate_col = f"{comparison}_rate_FC"

    if abundance_col not in df_all.columns or rate_col not in df_all.columns:
        return
    if "Sex" not in df_all.columns:
        return

    # 1) Basic filtering for abundance by ontology + sex
    counts_abn = (
        df_all.dropna(subset=[abundance_col])
        .groupby(["term description", "Sex"])[abundance_col]
        .size()
    )
    valid_pairs = counts_abn[counts_abn >= min_abundance_n].index
    if len(valid_pairs) == 0:
        return

    valid_pairs_df = pd.DataFrame(valid_pairs.tolist(), columns=["term description", "Sex"])
    df_all = pd.merge(df_all, valid_pairs_df, on=["term description", "Sex"], how="inner")
    if df_all.empty:
        return

    abundance_medians = (
        df_all.dropna(subset=[abundance_col])
        .groupby(["term description", "Sex"])[abundance_col]
        .median()
    )
    if abundance_medians.empty:
        return

    # 2) Extract Rate data (ALL with rate only)
    df_rate = df_all.dropna(subset=[rate_col])
    if df_rate.empty:
        return

    valid_pairs_df = abundance_medians.index.to_frame(index=False)
    df_rate = pd.merge(df_rate, valid_pairs_df, on=["term description", "Sex"], how="inner")
    if df_rate.empty:
        return

    counts_rate_all = df_rate.groupby(["term description", "Sex"]).size()
    valid_terms_rate = counts_rate_all[counts_rate_all >= min_rate_n_all].index
    if len(valid_terms_rate) == 0:
        return

    median_abn = abundance_medians.reindex(valid_terms_rate)
    median_rate_all = (
        df_rate.groupby(["term description", "Sex"])[rate_col]
        .median()
        .reindex(valid_terms_rate)
    )

    valid_mask = median_abn.notna() & median_rate_all.notna()
    if not valid_mask.any():
        return

    idx = median_abn[valid_mask].index
    plot_df = idx.to_frame(index=False)
    plot_df.columns = ["term description", "Sex"]
    plot_df["Abundance"] = median_abn[valid_mask].values
    plot_df["Rate"] = median_rate_all[valid_mask].values
    plot_df["n_rate_all"] = counts_rate_all.reindex(idx).values

    hue_order = sorted(plot_df["term description"].unique(), key=str)
    hue_colors = {t: color_map[t] for t in hue_order}
    style_markers = {"Female": "o", "Male": "X"}  # circle + cross
    
    # Setup Plot
    fig, ax = plt.subplots(figsize=(6.8, 7.8))
    
    # Background + guides first
    band_min, band_max = -0.07, 0.07
    ax.axvspan(band_min, band_max, color="gray", alpha=0.10, zorder=0)
    ax.axhspan(band_min, band_max, color="gray", alpha=0.10, zorder=0)
    
    ax.axvline(0, linestyle="-", color="black", linewidth=1.8, zorder=1)
    ax.axhline(0, linestyle="-", color="black", linewidth=1.8, zorder=1)
    
    for v in [0.07, -0.07]:
        ax.axvline(v, color="#bdbdbd", linestyle="--", linewidth=1.0, zorder=1)
        ax.axhline(v, color="#bdbdbd", linestyle="--", linewidth=1.0, zorder=1)
    
    # Data points next
    sns.scatterplot(
        data=plot_df, x="Abundance", y="Rate",
        hue="term description", hue_order=hue_order,
        style="Sex", style_order=["Female", "Male"],
        palette=hue_colors, markers=style_markers,
        s=140, alpha=0.85, edgecolor="black", linewidth=0.7, zorder=3, ax=ax, legend=False
    )
    
    # Labels/title/ticks after plotting
    ax.set_xlabel("Median Δ abundance (log2 FC)", fontweight="bold", fontsize=14)
    ax.set_ylabel("Median Δ rate (log2 FC)", fontweight="bold", fontsize=14)
    ax.set_title(
        f"{comparison} | {age or ''}\n{figure_name}",
        fontweight="bold",
        fontsize=16,
        pad=15
    )
    ax.tick_params(axis="both", labelsize=12)

    # Legend: "Ontology: Sex (count)"
    legend_handles = []
    for t in hue_order:
        for sex in ["Female", "Male"]:
            row = plot_df[(plot_df["term description"] == t) & (plot_df["Sex"] == sex)]
            if row.empty:
                continue
            legend_handles.append(Line2D(
                [0], [0],
                marker=style_markers[sex],
                color="none",
                markerfacecolor=hue_colors[t],
                markeredgecolor="black",
                markersize=11,
                linestyle="None",
                label=f"{t}: {sex} ({int(row.iloc[0]['n_rate_all'])})"
            ))

    ax.legend(
        handles=legend_handles,
        title="Ontology: Sex (n with rate data)",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=11,
        title_fontsize=12,
        frameon=True
    )

    plt.tight_layout()
    if output_file_destination:
        save_path = os.path.join(output_file_destination, "V4 Figure Gen")
        os.makedirs(save_path, exist_ok=True)
        fn = f"male and female {comparison}_{grouping}_{age}_{_clean_filename(figure_name)}_{_clean_filename(category)}.png"
        plt.savefig(os.path.join(save_path, fn), dpi=300, bbox_inches="tight")
        plt.show()
    plt.close()

def run_cate_prot_for_category_list(
    group_dict,
    categories,
    age,
    shared_toggle,
    output_file_destination,
    figure_generation_root,
    restriction_csv_path=None # Path to your significance spreadsheet
):
    # Load restriction file for filtering
    res_df = None
    if restriction_csv_path and os.path.exists(restriction_csv_path):
        res_df = pd.read_csv(restriction_csv_path)
        res_df['age'] = res_df['age'].astype(str)

    for category in categories:
        mapping_path = os.path.join(figure_generation_root, f"{category}.csv")
        if not os.path.exists(mapping_path): continue

        mapping_all = _ensure_term_description(pd.read_csv(mapping_path, encoding="cp1252"))
        mapping_all["Accession"] = mapping_all["Accession"].astype(str).str.strip()
        
        figs = mapping_all["Figure"].dropna().unique() if "Figure" in mapping_all.columns else [category]

        for fig_name in figs:
            slice_map = mapping_all[mapping_all["Figure"] == fig_name].copy()
            all_terms_in_fig = sorted(slice_map["term description"].dropna().unique().tolist())
            
            # Palette generation
            qual_colors = list(sns.color_palette("tab20")) + list(sns.color_palette("Dark2"))
            category_colors = {t: qual_colors[i % len(qual_colors)] for i, t in enumerate(all_terms_in_fig)}

            for cmp in ["E2vE3", "E4vE3"]:
                combined_rows = []

                # Build one combined dataframe (female + male)
                for grouping in group_dict:
                    turnover_path = os.path.join(output_file_destination, "Turnover", f"{grouping}_turnover.csv")
                    if not os.path.exists(turnover_path): 
                        continue

                    sex = "Female" if "Female" in grouping else ("Male" if "Male" in grouping else None)
                    if sex is None:
                        continue

                    turnover_master = pd.read_csv(turnover_path)
                    turnover_master = turnover_master.loc[:, ~turnover_master.columns.duplicated()]
                    turnover_master["Accession"] = turnover_master["Accession"].astype(str).str.strip()

                    # --- RESTRICTION FILTERING ---
                    if res_df is not None:
                        mask = (
                            (res_df['age'].str.lower() == str(age).lower()) &
                            (res_df['Analysis_Group'] == grouping) &
                            (res_df['Comparison'] == cmp) &
                            (res_df['Figure_Group'] == fig_name)
                        )
                        allowed_terms = res_df[mask]['Ontology'].unique().tolist()
                    else:
                        allowed_terms = all_terms_in_fig
                    
                    if not allowed_terms: 
                        continue
                    
                    # Apply filter to the mapping
                    sub_mapping = slice_map[slice_map["term description"].isin(allowed_terms)].copy()
                    if sub_mapping.empty: 
                        continue

                    # Merge turnover data
                    t_cols = ["Accession"] + [c for c in turnover_master.columns if cmp in c]
                    merged = pd.merge(sub_mapping, turnover_master[t_cols], on="Accession", how="inner")
                    
                    if shared_toggle:
                        t_cols_all = ["Accession"] + [c for c in turnover_master.columns if "E2vE3" in c or "E4vE3" in c]
                        m_all = pd.merge(sub_mapping, turnover_master[t_cols_all], on="Accession", how="inner")
                        shared_accs = m_all.dropna(subset=[f"E2vE3_rate_FC", f"E4vE3_rate_FC"])["Accession"].unique()
                        merged = merged[merged["Accession"].isin(shared_accs)]

                    if merged.empty: 
                        continue

                    merged["Sex"] = sex
                    combined_rows.append(merged)

                if not combined_rows:
                    continue

                combined = pd.concat(combined_rows, ignore_index=True)

                cate_plot_Quadrants(
                    combined,
                    comparison=cmp,
                    grouping="Female_Male",
                    category=category,
                    figure_name=str(fig_name),
                    color_map=category_colors,
                    age=age,
                    shared_toggle=shared_toggle,
                    output_file_destination=output_file_destination
                )


# 1. Define your paths
mapping_root = r"G:\Knock-in_Brain\Old_Mice\old KI ApoE\Figure_Generation"
restriction_file = r"G:\Knock-in_Brain\Old_Mice\old KI ApoE\Figure_Generation\V2 Paper proteins for rates.csv"

# 2. Set your parameters
groups = ["Female_Cyto", "Male_Cyto"]
mapping_categories = ["V2 Paper proteins"]
use_shared_only = False

# 3. Call the function
run_cate_prot_for_category_list(
    group_dict=groups,
    categories=mapping_categories,
    age=age,
    shared_toggle=use_shared_only,
    output_file_destination=output_file_destination,
    figure_generation_root=mapping_root,
    restriction_csv_path=restriction_file
)


# In[51]:


### Boxplots for Females E2 and E4 ###

import os
import textwrap
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def mito_markers_bar(
    group_list,
    mapping_csv_path,
    label,
    stat_test="wilcoxon",
):
    def compact_label(text, wrap_width=28, max_chars=52):
        short = textwrap.shorten(str(text), width=max_chars, placeholder="...")
        return textwrap.fill(short, width=wrap_width)

    FC_CUTOFF = 0.07
    SIG_RED = "#ff0000"
    SIG_LW = 2.2
    UNSHARED_GREEN = "#1ac938"

    # Only include these ontologies
    SELECTED_ONTOLOGIES = {
        "SNARE interactions in vesicular transport", 
        "Vesicle fusion",
        "Canonical glycolysis",
        "TCA cycle",
        "Ion transport by P-type ATPases", 
        "Proteasome core complex",
        "Regulation of RNA splicing",
        "Matrix",
        "OXPHOS",
        "Glutathione metabolism",
    }

    # 1. Load and clean mapping file
    mapping_df_all = pd.read_csv(mapping_csv_path, encoding="cp1252")
    mapping_df_all["Accession"] = mapping_df_all["Accession"].astype(str).str.strip()

    # Remove any potential duplicates in the mapping file itself
    if "Figure" not in mapping_df_all.columns:
        mapping_df_all["Figure"] = label
    if "Category" not in mapping_df_all.columns:
        raise ValueError("Mapping file must contain a 'Category' column.")
    mapping_df_all = mapping_df_all.drop_duplicates(subset=["Accession", "Category", "Figure"])

    # Restrict to selected ontologies
    mapping_df_all = mapping_df_all[mapping_df_all["Category"].isin(SELECTED_ONTOLOGIES)].copy()
    if mapping_df_all.empty:
        print("No rows left after ontology filter.")
        return

    # Force a single combined figure for all selected ontologies
    mapping_df_all["Figure"] = "All_Selected_Ontologies"
    figure_entries = ["All_Selected_Ontologies"]

    folder_path = os.path.join(output_file_destination, "All_Genotype_Fold_Changes")
    save_dir = os.path.join(output_file_destination, "V4 Figure Gen")
    os.makedirs(save_dir, exist_ok=True)

    stats_collector = []

    for fig_name in figure_entries:
        mapping_df = mapping_df_all[mapping_df_all["Figure"] == fig_name].copy()
        if mapping_df.empty:
            continue

        all_data = []
        for grouping in group_list:
            # Female only
            if "Female" not in str(grouping):
                continue

            file_path = os.path.join(folder_path, f"{grouping}_All_genotype_Fold_changes.csv")
            if not os.path.exists(file_path):
                continue

            data_df = pd.read_csv(file_path)
            data_df["Accession"] = data_df["Accession"].astype(str).str.strip()

            # Merge and immediately drop duplicates to prevent count inflation
            subset = pd.merge(data_df, mapping_df, on="Accession", how="inner")
            subset = subset.drop_duplicates(subset=["Accession", "Category"])

            subset["Analysis_Group"] = grouping
            melted = subset.melt(
                id_vars=["Accession", "Category", "Analysis_Group"],
                value_vars=["E2vE3_Fold_change", "E4vE3_Fold_change"],
                var_name="Genotype_Comparison",
                value_name="Fold_Change",
            )

            melted["Genotype_Comparison"] = melted["Genotype_Comparison"].replace(
                {"E2vE3_Fold_change": "E2vE3", "E4vE3_Fold_change": "E4vE3"}
            )
            all_data.append(melted)

        if not all_data:
            continue

        full_plot_df = pd.concat(all_data, ignore_index=True).dropna(subset=["Fold_Change"])

        # Define Sex and Fraction for proper grouping
        full_plot_df["Sex"] = full_plot_df["Analysis_Group"].apply(
            lambda x: "Male" if "Male" in str(x) else ("Female" if "Female" in str(x) else "Unknown")
        )
        full_plot_df["Fraction"] = full_plot_df["Analysis_Group"].apply(
            lambda x: "Cytosol" if "Cyto" in str(x) else ("Membrane" if "Mem" in str(x) else "Unknown")
        )

        # Keep only the two comparisons we care about
        full_plot_df = full_plot_df[full_plot_df["Genotype_Comparison"].isin(["E2vE3", "E4vE3"])].copy()
        
        # Shared = same protein appears in BOTH E2 and E4 within same ontology + fraction
        cmp_counts = (
            full_plot_df.groupby(["Accession", "Category", "Fraction"])["Genotype_Comparison"]
            .transform("nunique")
        )
        full_plot_df["Is_Shared"] = cmp_counts > 1

        # Iterate by Fraction; each plot includes BOTH E2vE3 and E4vE3 (female only)
        for fraction in full_plot_df["Fraction"].unique():
            if fraction == "Unknown":
                continue

            female_df = full_plot_df[
                (full_plot_df["Sex"] == "Female") &
                (full_plot_df["Fraction"] == fraction)
            ].copy()
          
            if female_df.empty:
                continue

            # Ensure no protein is counted twice in the same box
            female_df = female_df.drop_duplicates(
                subset=["Accession", "Category", "Genotype_Comparison"]
            )

            counts = female_df.groupby("Category")["Accession"].nunique()
            valid_cats = counts[counts >= 2].index.tolist()
            female_df = female_df[female_df["Category"].isin(valid_cats)]
            if female_df.empty:
                continue

            raw_cates = sorted(valid_cats)
            
            # Count unique proteins per ontology per comparison
            cat_cmp_counts = (
                female_df.groupby(["Category", "Genotype_Comparison"])["Accession"]
                .nunique()
                .unstack(fill_value=0)
            )
            
            plot_labels = []
            for cat in raw_cates:
                n_e2 = int(cat_cmp_counts.loc[cat, "E2vE3"]) if "E2vE3" in cat_cmp_counts.columns else 0
                n_e4 = int(cat_cmp_counts.loc[cat, "E4vE3"]) if "E4vE3" in cat_cmp_counts.columns else 0
                plot_labels.append(f"{compact_label(cat)}\n(E2:{n_e2}, E4:{n_e4})")
            
            cat_map = dict(zip(raw_cates, plot_labels))
            female_df["Category_Label"] = female_df["Category"].map(cat_map)

            # Hue = comparison only (E2 blue, E4 orange)
            female_df["Hue_Group"] = female_df["Genotype_Comparison"]
            present_hues = [h for h in ["E2vE3", "E4vE3"] if h in female_df["Hue_Group"].unique()]
            if not present_hues:
                continue

            palette = {
                "E2vE3": "#1f77b4",  # blue
                "E4vE3": "#ff7f0e",  # orange
            }

            fig_height = 2.4 + (len(plot_labels) * 0.72)
            fig, ax = plt.subplots(figsize=(13.5, fig_height))

            # Standard formatting
            ax.axvspan(-FC_CUTOFF, FC_CUTOFF, color="gray", alpha=0.10)
            ax.axvline(0, color="#7a7a7a", linestyle="--", linewidth=0.9, alpha=0.7)

            sns.boxplot(
                data=female_df,
                y="Category_Label",
                x="Fold_Change",
                hue="Hue_Group",
                hue_order=present_hues,
                order=plot_labels,
                palette=palette,
                width=0.90,
                gap=0.12,
                showfliers=False,
                boxprops=dict(edgecolor="black", linewidth=0.4),
                ax=ax,
            )

            # Robust Coordinate-Based Highlighting
            box_patches = [p for p in ax.patches if isinstance(p, PathPatch)]
            box_patches.sort(
                key=lambda p: (
                    round(p.get_path().vertices[:, 1].mean(), 2),
                    p.get_path().vertices[:, 1].mean(),
                )
            )

            plot_grid = []
            for label_val in plot_labels:
                for h_name in present_hues:
                    plot_grid.append((label_val, h_name))

            for (label_val, h_name), p_patch in zip(plot_grid, box_patches):
                orig_cat = [k for k, v in cat_map.items() if v == label_val][0]
                box_data = female_df[
                    (female_df["Category"] == orig_cat) &
                    (female_df["Hue_Group"] == h_name)
                ]["Fold_Change"].dropna()

                if not box_data.empty:
                    med = box_data.median()
                    pval = 1.0
                    if stat_test == "wilcoxon" and len(box_data) >= 3 and not (box_data == 0).all():
                        try:
                            _, pval = stats.wilcoxon(box_data)
                        except Exception:
                            pval = 1.0
                    # else:
                    #     pval = stats.ttest_1samp(box_data, 0)[1] if len(box_data) >= 2 else 1.0

                    stats_collector.append(
                        {
                            "Figure_Group": fig_name,
                            "Fraction": fraction,
                            "Sex": "Female",
                            "Ontology": orig_cat,
                            "Comparison": h_name,
                            "Median_Log2FC": med,
                            "P_Value": pval,
                            "Protein_Count": len(box_data),
                        }
                    )

                    if pval < 0.05 and abs(med) > FC_CUTOFF:
                        p_patch.set_edgecolor(SIG_RED)
                        p_patch.set_linewidth(SIG_LW)
                        p_patch.set_zorder(10)

                    fc = list(p_patch.get_facecolor())
                    fc[3] = 0.5
                    p_patch.set_facecolor(fc)

            # Stripplot and Legend
            sns.stripplot(
                data=female_df[female_df["Is_Shared"]],
                y="Category_Label",
                x="Fold_Change",
                hue="Hue_Group",
                hue_order=present_hues,
                order=plot_labels,
                dodge=True,
                jitter=0.18,
                size=4.8,
                alpha=0.8,
                palette=palette,
                linewidth=0.3,
                edgecolor="black",
                legend=False,
                ax=ax,
            )

            unshared = female_df[~female_df["Is_Shared"]]
            if not unshared.empty:
                sns.stripplot(
                    data=unshared,
                    y="Category_Label",
                    x="Fold_Change",
                    hue="Hue_Group",
                    hue_order=present_hues,
                    order=plot_labels,
                    palette={h: UNSHARED_GREEN for h in present_hues},
                    dodge=True,
                    jitter=0.18,
                    size=5.5,
                    marker="D",
                    linewidth=0.0,
                    edgecolor="none",
                    alpha=0.95,
                    legend=False,
                    ax=ax,
                )

            # Titles & Saving
            ax.set_title(f"{age} | Selected Ontologies | {fraction} | Females", fontsize=13)
            ax.set_xlabel("Fold Change (log2)", fontsize=11)

            leg_handles, leg_labels = ax.get_legend_handles_labels()
            unshared_legend = Line2D(
                [0], [0],
                marker="D",
                color="w",
                markerfacecolor=UNSHARED_GREEN,
                markeredgecolor="none",
                markeredgewidth=0.0,
                markersize=9,
                linestyle="None",
                label="Unshared proteins",
            )
          
            shared_legend = Line2D(
                [0], [0],
                marker="o",
                color="w",
                markerfacecolor="black",
                markeredgecolor="black",
                markeredgewidth=0.8,
                markersize=7,
                linestyle="None",
                label="Shared (in both E2 and E4)",
            )
            
            unshared_legend = Line2D(
                [0], [0],
                marker="D",
                color="w",
                markerfacecolor=UNSHARED_GREEN,
                markeredgecolor="none",
                markeredgewidth=0.0,
                markersize=9,
                linestyle="None",
                label="Unshared proteins",
            )

            ax.legend(
                handles=list(leg_handles) + [ unshared_legend],
                labels=list(leg_labels) + [ "Unshared proteins"],
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),  # move below plot
                ncol=3,                        # adjust 2-4 depending on width
                fontsize=10,
                frameon=True
            )

            plt.tight_layout(rect=[0.06, 0.08, 0.98, 0.98])
            plt.savefig(
                os.path.join(save_dir, f"Female Comparison_Selected_Ontologies_{fraction}_Cyto_E2_and_E4.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.show()
            plt.close()

    # Save unique statistics
    if stats_collector:
        stats_df = pd.DataFrame(stats_collector).drop_duplicates()
        stats_df.to_csv(
            os.path.join(save_dir, f"{label}_Consolidated_Statistics.csv"),
            index=False,
        )


# =========================
# run
# =========================
# output_file_destination = r"G:\Knock-in_Brain\Old_Mice\old KI ApoE"  # set this
# age = "Old"  # set this

group_dict = ["Female_Cyto"]  # female only
categories = ["V2 Paper proteins"]
label = "V2 Paper proteins"

for label in categories:
    mapping_csv = rf"G:\Knock-in_Brain\Old_Mice\old KI ApoE\Figure_Generation\{label}.csv"
    mito_markers_bar(
        group_dict,
        mapping_csv,
        label,
        stat_test="wilcoxon",
    )
  

