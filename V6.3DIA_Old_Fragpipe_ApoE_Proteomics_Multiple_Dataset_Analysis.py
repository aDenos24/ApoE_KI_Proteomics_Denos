#!/usr/bin/env python
# coding: utf-8

# 1. Exchange A2/A3 for E2/E3 and for A4/A3
# 2. ****The previous experiment used the same set on controls (E3, or A3 as it calls it). We have an E3 set for E2 and E4, so we will need to adjust for that****two opitions checks file name to see if E4v3 or E2v3... 2nd opition make two seperate folders and then run the first block of code twice?... is it just an if, else at the beginning and then the same code throughout....need to think about this one... E4vE2 shouldn't matter, it's just the other 2, I think if else statement and then make sure data is the graph that shows FC relative to E2v3 and E4v3
# 3. Change inputs from peaks friendly to fragpipe friendly
# 4. Convert to a .py that can run on Spyder, so we can avoid using google (data transferring gets super annoying)
# 
# Notes:
# V2: Adapted from Nates code to be compatible with Fragpipe outputs. This version also makes it easier to save files and creates necessary file folders.
# V3: Ariel- The way we calculate FC has been changed and is now an average of cage mate FC for D0, D1, and D2. I also changed where a and b are assigned, they were being assigned b and a which was wrong. 
# V4: Ariel- Adapted the create_rate to work with inputs from fragpipe and deuteRater files that have E2 and E3, and E4 and E3 together.
# V5: Ariel- Refined for Rate Comparisons, Added a protein level turnover analysis
# v6: Ariel- worked through some errors that will come up if using pandas version 3, something that gave an error for each time it was iterated (In the abundance string block).
# v6DIA: Ariel- Adapted to conform with DIA inputs. I also made it so in the string ontology stats, the BH p-value is not used, but the formulated p-value. This version copied from V5, which unfortunately does not contain the changes from V4. I copied some of the V4 changes from V4.4Y which included deleting the *10 in abundance string FC, and also adding the filter_by_comparison in create_rate. The imputation calculation was changed with some data transformations and separating into genotypes. The calculation before was taking all the values in the sample column, instead of the row for the individual protein. Changed p-value calculation  ***Note: there are multiple areas to input significance cutoffs. May 27, 2025 **
# V6.1YOUNG: Edited to take in filenames from Young Dataset. Changed Rate stuff to be compatible with Deut_v6, made it so the Rate_RNC file contains the BH corrected p-value for the ontologies for the Rate and Abundance.
# V6.2: unfortunately i did not make a note about what i had changed. possibly adding the groupings
# V6.3: Due to a genotype flip and a poor dia file, this will not perform the fc calculation for those bad files. We do not want to impute them because it could skew the data. this will impact the p-val calculation since it needs 3 points, so i will likely make it find a p-value within replicates. Also replaced "alpha" with "p_val_alpha", so that alpha in graphing does not reset our significance variable. Made Gender-Fraction a part of group_dict, and added to many blocks the ability to loop over group_dict. Added some categorical based proteostasis plots and Mitochondria specific plots
# 

# In[2]:


#!pip install bioinfokit
#!pip install seaborn
#!pip install seaborn[stats]

from IPython.display import display, HTML
from pandas.core.algorithms import duplicated
from scipy import stats as st
from scipy.stats import ttest_ind_from_stats
from scipy.stats import combine_pvalues
import math
import os
import glob
import pandas as pd
import re
import numpy as np
from numpy.ma.core import mean
import matplotlib as mpl
from statsmodels.stats.multitest import fdrcorrection
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
import csv
from sklearn.impute import KNNImputer

from numpy.core.shape_base import atleast_3d


# In[3]:


# Parameter Settings
### Set significance for p-val (p_val_alpha) and FC ###
p_val_alpha = 0.1
FC = np.log2(1.5)
Onto_FC = 0.01  # Ontology Fold Change Cutoff
significance_cutoff = np.log10(p_val_alpha)*-10 

combined_proteins_files = r"E:\Old_Mice_KI\Old_Mice_Fragpipe_DIA\combined_proteins"
unique_peptides_file_location = r"E:\Old_Mice_KI\Old_Mice_Fragpipe_DIA\unique_peptides"
output_file_destination = r"E:\Old_Mice_KI\V6.3 Old Data Analysis"
group_dict = {'Female':'FB', 'Male':'MB', 'Membrane':'BM','Cytosol':'BC','All':'B','Female_Mem':'FBM','Female_Cyto':'FBC','Male_Mem':'MBM','Male_Cyto':'MBC'}

# Add the path for your Ontology creating files in the middle of the code#
# You will need to update this ontology information and rerun the cells with these datafiles

folders = ['Normalized','PVFC','Figures','primary_PVFC','Raw_Data','String_Ontology_Stats','Calculated_Rates','Boxplots','Rate_FC_DF','Turnover','All_Genotype_Fold_Changes']
for folder in folders:
    path = os.path.join(output_file_destination, folder)
    try:
        os.makedirs(path,exist_ok=True)
        print('Your file folders have been created successfully')
    except OSError as error:
        print('Directory cannot be created')


# In[4]:


import os
import re
import glob
import numpy as np
import pandas as pd
from scipy import stats

where_are_the_files = combined_proteins_files
os.chdir(where_are_the_files)

# --- 1. METADATA PARSING ---
def parse_metadata_from_name(filename):
    """Parses 'E4v3_OFBM2_JE1068' -> (e4v3, O, F, BM)"""
    match = re.search(r'([Ee][24]v[23])_([A-Z])([FM])([A-Z]+)(\d)', filename)
    if match:
        comp, age, sex, compartment, rep_num = match.groups()
        return (comp, age, sex, compartment)
    return None

# --- 2. TARGETED CLEANING (JE1064 Rule) ---
def apply_targeted_cleaning(df, filename):
    # 1. OF-2v3-E3-D0-2 is actually E2. Remove from mem and cyto file    
    if "JE1064" in filename or "JE1065" in filename:
        cols_to_drop = [c for c in df.columns if 'D0' in c]
        df = df.drop(columns=cols_to_drop)
        print(f"    [Filter] {filename}: Removed sparse D0 columns.")
        
    # 2. Swap E3 and E4 for these specific files for day2
    if "JE1078" in filename or "JE1074" in filename:
        # We use a mapping with placeholders to avoid E3 -> E4 -> back to E3
        new_columns = []
        for col in df.columns:
            if 'E3D2' in col:
                new_columns.append(col.replace('E3D2', 'TEMP_E4'))
            elif 'E4D2' in col:
                new_columns.append(col.replace('E4D2', 'E3D2'))
            else:
                new_columns.append(col)
        
        # Now replace the placeholder with the final E4
        df.columns = [c.replace('TEMP_E4', 'E4D2') for c in new_columns]
        print(f"    [Swap] {filename}: Swapped E3 and E4 labels.")
      
    # 3. Sparse E4D1 Data
    if "JE1067" in filename:   ##OFBC1
        cols_to_drop = [c for c in df.columns if 'D1' in c]
        df = df.drop(columns=cols_to_drop)
        print(f"    [Filter] {filename}: Removed sparse D1 columns.")
    if "JE1044" in filename:  ###YFBM1
        cols_to_drop = [c for c in df.columns if 'D2' in c]
        df = df.drop(columns=cols_to_drop)
        print(f"    [Filter] {filename}: Removed sparse D1 columns.")
    return df
  
# --- 3. MAIN PROCESSING LOOP ---
all_files = glob.glob(os.path.join(where_are_the_files, '*.tsv'))
biological_groups = {}

for fpath in all_files:
    meta = parse_metadata_from_name(os.path.basename(fpath))
    if meta:
        biological_groups.setdefault(meta, []).append(fpath)

for group_id, paths in biological_groups.items():
    comp, age, sex, fraction = group_id
    print(f"\n--- Processing: {comp} | {sex} | {fraction} ---")
    
    pooled_log2_ratios = []

    for fpath in paths:
        fname_full = os.path.basename(fpath)
        fname_base = fname_full.replace('.tsv', '')
        
        # A. Load Data
        dataDF = pd.read_csv(fpath, sep='\t').rename(columns={'Protein.Ids':'Accession'}).set_index('Accession')
        dataDF.columns = [re.search(r'E[234]D[012]', col).group(0) if re.search(r'E[234]D[012]', col) else col for col in dataDF.columns]
        
        # B. Apply JE1064/JE1067 Cleaning
        dataDF = apply_targeted_cleaning(dataDF, fname_full)
        
        # C. UNIQUE PEPTIDE LOGIC (RE-INSERTED)
        try:
            uniq_path = os.path.join(unique_peptides_file_location, f"{fname_base}.tsv")
            uniqcou = pd.read_csv(uniq_path, sep='\t').rename(columns={'Protein ID':'Accession'}).set_index('Accession')
            uniqcou = uniqcou[['Unique Peptides']]
            uniqcou_filtered = uniqcou.loc[uniqcou['Unique Peptides'] >= 2]
            
            # Inner merge ensures we only keep proteins with 2+ peptides for this specific file
            dataDF = pd.merge(dataDF, uniqcou_filtered, how='inner', on='Accession')
        except FileNotFoundError:
            print(f"   [Warning] Unique peptide file not found for {fname_base}. Skipping filter.")

        # D. SLOPE NORMALIZATION (Run on each individual file)
        def slope_normalize(input_df, filename="Unknown"):
            # --- 1. Log and Initial Normalization ---
            df_to_normalize = input_df.copy()
            df_to_normalize = np.log2(df_to_normalize).replace(-np.inf, np.NaN)
        
            for sample in df_to_normalize.columns:
                df_to_normalize[sample] = df_to_normalize[sample] - np.mean(df_to_normalize[sample].dropna())
            
            df_to_normalize['protein_avg'] = df_to_normalize.mean(axis=1)
        
            # --- 2. Slope Correction ---
            for sample in [c for c in df_to_normalize.columns if c != 'protein_avg']:
                y, x = df_to_normalize['protein_avg'], df_to_normalize[sample]
                mask = x.notna() & y.notna()
                if mask.sum() > 1:
                    slope = st.linregress(x[mask], y[mask])[0]
                    df_to_normalize[sample] = df_to_normalize[sample] / slope
                    
            normalized_DF = df_to_normalize.filter(regex='E[234]D[012]')
            
            # --- 3. The "Smart" Imputation Function with Reporting ---
        # --- 3. The "2-Value Minimum" Imputation Function ---
            def smart_impute(sub_df, allele_label):
                sub_df_t = sub_df.T
                
                # STRICT RULE: Must have at least 2 real values regardless of total columns
                threshold = 2 
                
                total_proteins = len(sub_df_t.columns)
                # Identify proteins that meet the 2-value minimum
                valid_mask = sub_df_t.notna().sum() >= threshold
                valid_proteins = sub_df_t.columns[valid_mask]
                
                # Discarded: Anything with 0 or 1 value
                discarded_proteins = sub_df_t.columns[~valid_mask]
                
                if len(valid_proteins) > 0:
                    # KNN Imputer only runs on the ones we kept
                    # If a 2-column set has 2 values, nothing is actually imputed.
                    # If a 3-column set has 2 values, the 3rd is imputed.
                    imputer = KNNImputer(n_neighbors=1 if len(sub_df_t) < 3 else 2)
                    
                    original_nans = sub_df_t[valid_proteins].isna()
                    cells_to_impute_count = original_nans.sum().sum()
                    
                    imputed_data = imputer.fit_transform(sub_df_t[valid_proteins])
                    imputed_df = pd.DataFrame(imputed_data, columns=valid_proteins, index=sub_df_t.index)
                    
                    # Add tiny jitter to the newly filled cells to prevent p-value artifacts
                    jitter = np.random.normal(0, 1e-6, imputed_df.shape)
                    imputed_df = imputed_df + (original_nans * jitter)
                    
                    # Reconstruct the dataframe
                    # Keep imputed values for valid proteins, set discarded to NaN
                    final_sub_t = pd.DataFrame(index=sub_df_t.index, columns=sub_df_t.columns)
                    final_sub_t[valid_proteins] = imputed_df
                    final_sub_t[discarded_proteins] = np.nan
                    
                    print(f"      [{allele_label}] Total: {total_proteins} | Kept: {len(valid_proteins)} | Discarded: {len(discarded_proteins)} | Imputed Cells: {cells_to_impute_count}")
                else:
                    final_sub_t = pd.DataFrame(np.nan, index=sub_df_t.index, columns=sub_df_t.columns)
                    print(f"      [{allele_label}] Warning: ZERO proteins met the 2-value threshold.")
        
                return final_sub_t.T
        
            # Process Alleles
            print(f"   [Normalization & Imputation Report for {filename}]")
            E3_df = normalized_DF.filter(regex='E3')
            E24_df = normalized_DF.filter(regex='E[24]')
            
            return pd.concat([smart_impute(E3_df, "E3"), smart_impute(E24_df, "E2/4")], axis=1)

        numeric_cols = [c for c in dataDF.columns if re.search(r'E[234]D[012]', c)]
        data_only = dataDF[numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        # Now pass only the numeric data to your normalization function
        norm_df = slope_normalize(data_only, filename=fname_base)
        norm_df.to_csv(rf'{output_file_destination}\Normalized\{fname_base}.csv')
        #display(norm_df)
        # E. Calculate Individual Log2 Fold Changes
        allele_a, allele_b = ('E3', 'E2') if 'E2' in comp else ('E3', 'E4')
        
        for t in ['D0', 'D1', 'D2']:
            a_col = [c for c in norm_df.columns if allele_a + t in c]
            b_col = [c for c in norm_df.columns if allele_b + t in c]
            
            if a_col and b_col:
                            # 1. Grab values
                            val_a = norm_df[a_col[0]]
                            val_b = norm_df[b_col[0]]
                            
                            # 2. Subtract (Pandas handles NaNs automatically: Value - NaN = NaN)
                            log2fc = val_b - val_a
                            
                            # 3. Explicit safety: If either value is 0 (unlikely in Log2) or NaN, set FC to NaN
                            # This ensures you only get a ratio if both days exist in the data
                            log2fc = log2fc.mask(val_a.isna() | val_b.isna())
                            
                            log2fc.name = f"{fname_base}_{t}"
                            pooled_log2_ratios.append(log2fc)
# --- 4. AGGREGATE STATS & DEBUG EXPORT ---
    if not pooled_log2_ratios: continue
    
    # This is the "Full Matrix" of every individual FC before averaging
    group_combined_df = pd.concat(pooled_log2_ratios, axis=1)
    
    # Calculate the stats we need for debugging
    final_stats = pd.DataFrame(index=group_combined_df.index)
    final_stats['Obs_Count'] = group_combined_df.notna().sum(axis=1)
    final_stats['Fold_change'] = group_combined_df.mean(axis=1)
    
    # Calculate P-value (with your existing safety check)
    def calculate_single_p(row):
        obs = row.dropna()
        if len(obs) < 3: return np.nan
        # One-sample t-test against 0
        _, p = stats.ttest_1samp(obs, popmean=0)
        return p

    final_stats['P_val'] = group_combined_df.apply(calculate_single_p, axis=1)

    # --- SAVE THE DEBUG FILE ---
    # Merge the raw points with the final stats for a complete picture
    debug_df = pd.concat([final_stats, group_combined_df], axis=1)
    
    group_name = f"{comp}_{age}{sex}{fraction}"
#    debug_path = os.path.join(output_file_destination, f"DEBUG_Individual_FCs_{group_name}.csv")
    
    # Ensure directory exists
    #os.makedirs(output_file_destination, exist_ok=True)
   #debug_df.to_csv(rf"{output_file_destination}\PVFC\DEBUG_Individual_FCs_{group_name}.csv")
    
    print(f"   [Debug Export] Saved individual FC matrix for {group_name} to CSV.")
################### BH correction ######################
    from statsmodels.stats.multitest import fdrcorrection

    def performBH_correction(input_df, alpha=p_val_alpha, col_name='P_val'):
        # Drop NaNs before correction to avoid errors
        clean_df = input_df.dropna(subset=[col_name]).copy()
        
        if len(clean_df) > 0:
            rejected, pvals_corrected = fdrcorrection(clean_df[col_name], alpha=alpha, method='indep')
            clean_df['Significant'] = rejected
            clean_df['FDR-adjusted'] = pvals_corrected
            # Calculate BH log for the coloring logic if needed
            clean_df['(-10)log10(BH)'] = -10 * np.log10(clean_df['FDR-adjusted'].replace(0, np.nan))
        
        return clean_df
    final_stats = performBH_correction(final_stats, alpha=p_val_alpha, col_name='P_val')
    #display(final_stats)
    def plotVP_pooled(df, title_name, output_folder, fc_cutoff=1.0, bh_alpha=p_val_alpha):
        # 1. Use string labels instead of numbers for predictable coloring
        df['Color_Category'] = 'Non-Significant'
        
        up_mask = (df['Significant'] == True) & (df['Fold_change'] >= fc_cutoff)
        down_mask = (df['Significant'] == True) & (df['Fold_change'] <= -fc_cutoff)
        
        df.loc[up_mask, 'Color_Category'] = 'Significant Up'
        df.loc[down_mask, 'Color_Category'] = 'Significant Down'
    
        # 2. Define a hardcoded color map (Hex codes for high-contrast visibility)
        color_map = {
            'Non-Significant': '#d3d3d3',   # Light Gray
            'Significant Up': '#E1BE6A',     # Muted Gold/Yellow
            'Significant Down': '#40B0A6'    # Teal/Blue
        }
        
        # DEBUG PRINT: Verify counts to ensure the masks are working
        print(f"Group {title_name}: {sum(up_mask)} Sig Up, {sum(down_mask)} Sig Down, {len(df) - sum(up_mask|down_mask)} Non-Sig")
    
        sns.set_style('white')
        plt.figure(figsize=(10, 10))
        sns.set(style='white', context='talk')
        
        # 3. Draw Threshold Lines
        plt.axvline(x=fc_cutoff, linestyle=':', color='gray', alpha=0.5)
        plt.axvline(x=-fc_cutoff, linestyle=':', color='gray', alpha=0.5)
        
        # Note: If using -10*log10(P), 0.05 sits at 13.01. If using -log10(P), it sits at 1.3.
        # The current code uses -10*log10(PV)
        p_threshold = -10 * np.log10(0.05)
        plt.axhline(y=p_threshold, linestyle=':', color='red', alpha=0.4, label='p=0.05') 
    
        # 4. Plotting with the fixed color map
        VP = sns.scatterplot(
            x='Fold_change',
            y='-10log10(PV)', 
            data=df,
            hue='Color_Category',
            palette=color_map,
            hue_order=['Non-Significant', 'Significant Down', 'Significant Up'],
            legend=True, # Set to True once to verify the categories
            s=350,
            alpha=0.7,
            edgecolor='white'
        )
    
        plt.xlabel("Log2 Fold Change")
        plt.ylabel("-10*log10(Uncorrected P-value)")
        plt.title(f'P-value vs. FC: {title_name}', fontsize=20)
        
        # Adjust limits based on your data spread
        #plt.xlim(-6, 6)
        #plt.ylim(0, 25) 
    
        save_path = os.path.join(output_folder, f"{title_name}_VP.png")
        # Ensure the directory exists before saving
        os.makedirs(output_folder, exist_ok=True)
        
        plt.show() 
        # plt.savefig(save_path, format="png", transparent=True)
        plt.close() 
        return VP
    # A. Calculate -10log10(P_val) for the Y-axis
    final_stats['-10log10(PV)'] = -10 * np.log10(final_stats['P_val'].replace(0, np.nan))  
    # C. Generate the Plot
    group_name = f"{comp}_{age}{sex}{fraction}"
    plotVP_pooled(
        final_stats, 
        title_name=group_name, 
        output_folder=os.path.join(output_file_destination, "Figures"),
        fc_cutoff=1.0 # Adjust your FC threshold here
    )
    display(final_stats)
    # Metadata and Save
    final_stats['Sex'], final_stats['Comp'], final_stats['Age'] = sex, fraction, age
    out_path = os.path.join(output_file_destination, f"{comp}_{age}{sex}{fraction}_Stats.csv")
    final_stats.to_csv(rf"{output_file_destination}\PVFC\{comp}_{age}{sex}{fraction}_Stats.csv")
    print(f"   [Success] Saved pooled stats to {os.path.basename(out_path)}")


# In[5]:


import numpy as np
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import combine_pvalues
from statsmodels.stats.multitest import fdrcorrection

# Keep your original dictionary exactly as is
group_dict = {'Female':'FB', 'Male':'MB', 'Membrane':'BM','Cytosol':'BC','All':'B','Female_Mem':'FBM','Female_Cyto':'FBC','Male_Mem':'MBM','Male_Cyto':'MBC'}

def grouping_files(grouping=None):
    # --- Paths ---
    where_are_the_files = rf'{output_file_destination}\PVFC'
    os.chdir(where_are_the_files)
    all_file_names = [i for i in glob.glob('*.{}'.format('csv'))]
    
    primary_E2vE3_PVFC = pd.DataFrame()
    primary_E4vE3_PVFC = pd.DataFrame()

    # --- 1. Global View Histogram (Plots all files first) ---
    for file in all_file_names:
        df = pd.read_csv(file)
        if 'Fold_change' in df.columns:
            plt.hist(df['Fold_change'], bins=50, alpha=0.5, label=file)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.xlim(-1,1)
    plt.title(f"Fold Change Distributions - Group: {grouping if grouping != '' else 'Total Brain (B)'}")
    plt.show()

    # --- 2. Grouping Logic (Matching your original style) ---
    for dataSet in all_file_names:
        fileName = dataSet.strip('.csv')
        PVFC_DF = pd.read_csv(dataSet).set_index('Accession').filter(regex='P_val|Fold_change')
 
        # Slicing as you had it
        separate = fileName[5:9] 
        key = group_dict[grouping]
        
        if key in separate:
            if 'E2v3' in dataSet:
                primary_E2vE3_PVFC = pd.concat([primary_E2vE3_PVFC, PVFC_DF])
                print(f'Passed E2: {separate} ({fileName})')
            elif 'E4v3' in dataSet:
                primary_E4vE3_PVFC = pd.concat([primary_E4vE3_PVFC, PVFC_DF])
                print(f'Passed E4: {separate} ({fileName})')
        else:
            # print(f'Nope this did not pass: {separate}')
            pass

    # --- 3. Combined Function (Fixed for N=1 and variable scope) ---
    def combine_PV_and_FC(input_PVFC_DF):
        if input_PVFC_DF.empty:
            return None

        protein_list = input_PVFC_DF.index.drop_duplicates()
        pv_df = input_PVFC_DF.copy().filter(regex='P_val')
        combined_PV_dict = {}

        for protein in protein_list:
            # FIX: Use .loc to handle single vs multiple rows safely
            vals = pv_df.loc[protein, 'P_val']
            
            # Ensure vals is always a flat array of numbers (no NaNs)
            if isinstance(vals, pd.Series):
                pv_array = vals.dropna().values
            else:
                pv_array = np.array([vals]) if pd.notna(vals) else np.array([])

            # FIX: combine_pvalues requires at least 2 values
            if len(pv_array) > 1:
                combined_pv = combine_pvalues(pv_array, method='mudholkar_george')[1]
            elif len(pv_array) == 1:
                combined_pv = pv_array[0]
            else:
                combined_pv = np.nan
            
            combined_PV_dict[protein] = combined_pv

        # Calculate Average fold-change
        fc_df = input_PVFC_DF.copy().filter(regex='Fold_change')
        fc_df = fc_df.groupby(by='Accession').mean()

        # Build Dataframe
        clean_PV_DF = pd.DataFrame.from_dict(combined_PV_dict, orient='index', columns=['fisher_combined_PV'])
        cleaned_PVFC_DF = pd.concat([clean_PV_DF, fc_df], axis=1)
        
        # Handle log math safely
        cleaned_PVFC_DF = cleaned_PVFC_DF.dropna(subset=['fisher_combined_PV'])
        cleaned_PVFC_DF['-10log10(comb_PV)'] = np.log10(cleaned_PVFC_DF['fisher_combined_PV'].astype(float)) * -10

        # FIX: Define alpha locally since it's used inside the correction
        local_alpha = p_val_alpha
        
        def performBH_correction(input_df, alpha_level=p_val_alpha, col_name=None):
            rejected, pvals_corrected = fdrcorrection(input_df[col_name], alpha=alpha_level, method='indep', is_sorted=False)
            input_df['Significant'] = rejected
            input_df['FDR-adjusted'] = pvals_corrected
            input_df['(-10)log10(BH)'] = np.log10(input_df['FDR-adjusted'].astype(float)) * -10
            return input_df

        cleaned_PVFC_DF = performBH_correction(cleaned_PVFC_DF, alpha_level=local_alpha, col_name="fisher_combined_PV")
        cleaned_PVFC_DF.index.name = 'Accession'
        print('checking index')
        print(cleaned_PVFC_DF.index.name)
        return cleaned_PVFC_DF

    # --- 4. Process and Save (Using your original paths) ---
    if not primary_E2vE3_PVFC.empty:
        primary_E2vE3_stats = combine_PV_and_FC(primary_E2vE3_PVFC)
        if primary_E2vE3_stats is not None:
            save_path = rf'{output_file_destination}\primary_PVFC\{grouping}_E2vE3_primary_PVFC.csv'
            primary_E2vE3_stats.to_csv(save_path, index=True)
            print(f"   [Saved] {grouping} E2vE3")

    if not primary_E4vE3_PVFC.empty:
        primary_E4vE3_stats = combine_PV_and_FC(primary_E4vE3_PVFC)
        if primary_E4vE3_stats is not None:
            save_path = rf'{output_file_destination}\primary_PVFC\{grouping}_E4vE3_primary_PVFC.csv'
            primary_E4vE3_stats.to_csv(save_path, index=True)
            print(f"   [Saved] {grouping} E4vE3")

# Execution loop exactly as you had it
for group in group_dict:
    print(f"\nProcessing Group Label: '{group}'")
    grouping_files(grouping=group)


# In[6]:


def all_genotype_groupings(grouping=None):
  E2vE3_primary_PVFC_df = pd.read_csv(rf'{output_file_destination}\primary_PVFC\{grouping}_E2vE3_primary_PVFC.csv').set_index('Accession').filter(regex='Fold').rename(columns={'Fold_change':'E2vE3_Fold_change'})
  E4vE3_primary_PVFC_df = pd.read_csv(rf'{output_file_destination}\primary_PVFC\{grouping}_E4vE3_primary_PVFC.csv').set_index('Accession').filter(regex='Fold').rename(columns={'Fold_change':'E4vE3_Fold_change'})
  All_genotype_Fold_changes = pd.concat([E2vE3_primary_PVFC_df,E4vE3_primary_PVFC_df],axis=1)
  All_genotype_Fold_changes.to_csv(rf'{output_file_destination}\All_Genotype_Fold_Changes\{grouping}_All_genotype_Fold_changes.csv',index=True)

  def plotVP(input_df):
    df = input_df
    sns.set_style('white')
    plt.figure(figsize=(10, 10))
    sns.set(style='white', context='talk')
    plt.axvline(x=FC, ymin=0, ymax=1, linestyle=':',color='gray')
    plt.axvline(x=-FC, ymin=0, ymax=1, linestyle=':',color='gray')
    plt.axhline(y=FC, xmin=0, xmax=1, linestyle=':',color='gray')
    plt.axhline(y=-FC, xmin=0, xmax=1, linestyle=':',color='gray')
    # plt.xlabel("Fold_change")
    # plt.ylabel("-10*log10(BH)")
    plt.title(f'Fold Change vs. Fold Change',fontsize=30)
    # plt.xlim(-3, 3)
    VP = sns.scatterplot(x='E2vE3_Fold_change',
                        y='E4vE3_Fold_change',
                        data=All_genotype_Fold_changes,
                        legend=False,
                        palette='cividis',
                        s = 350,
                        alpha=0.8)
    plt.savefig(rf'{output_file_destination}\All_Genotype_Fold_Changes\{grouping}_All_genotype_Fold_changes.svg',format="svg",transparent=True)
    return(VP)
  plotVP(All_genotype_Fold_changes)
  ###################################### Genotype Level Below ########################################################################################
  
  colors = ['#306998','#646464','#FFD43B']
  custom_pal = sns.color_palette(colors)
  change_cutoff = FC
  
  def plotVP(input_df,
             plot_title=None,
             FC_column_name=None,
             PV_column_name=None,
             fractions=None,
             comparison=None,
             style=None):
  
    df = input_df.copy()
    plt.figure(figsize=(10, 10))
    custom_params = {'axes.linewidth': 3}
    sns.set(style='ticks', context='paper',font='sans-serif', font_scale=1, color_codes=True,rc=custom_params)
  
    plt.axvline(x=change_cutoff, ymin=0, ymax=1, linestyle=':',color='gray')
    plt.axvline(x=-change_cutoff, ymin=0, ymax=1, linestyle=':',color='gray')
    plt.axhline(y=significance_cutoff, xmin=0, xmax=1, linestyle=':',color='gray')
    plt.xlabel("log2(fold change)", fontweight ='bold', size=20)
    plt.ylabel("-10log10(comb_PV)", fontweight ='bold',size=20)
    plt.title(f'{comparison} {grouping} {plot_title} P-value vs. Fold Change',fontsize=30)
    plt.tick_params(axis='both', which='major', labelsize=15,length = 5,color = 'black',width =3)
    plt.xlim(-4,4)
    df['cutoff'] = ''
    
    sigUp_count = len(df.loc[((df[FC_column_name] >= change_cutoff)) & (df[PV_column_name] >= significance_cutoff),['cutoff']].index)
    sigDown_count = len(df.loc[((df[FC_column_name] <= -change_cutoff)) & (df[PV_column_name] >= significance_cutoff),['cutoff']].index)
    no_change1 = len(df.loc[((df[FC_column_name] < change_cutoff) | (df[FC_column_name] > -change_cutoff)) & (df[PV_column_name] < significance_cutoff),['cutoff']].index)
    no_change2 = len(df.loc[((df[FC_column_name] < change_cutoff) | (df[FC_column_name] > -change_cutoff)) & (df[PV_column_name] >= significance_cutoff),['cutoff']].index)
    no_change_total = (no_change1 + no_change2) - (sigUp_count + sigDown_count)
  
    df.loc[((df[FC_column_name] < change_cutoff) | (df[FC_column_name] > -change_cutoff)) & (df[PV_column_name] < significance_cutoff),['cutoff']] = f"━{str(no_change_total)}"
    df.loc[((df[FC_column_name] < change_cutoff) | (df[FC_column_name] > -change_cutoff)) & (df[PV_column_name] >= significance_cutoff),['cutoff']] = f"━{str(no_change_total)}"
    df.loc[((df[FC_column_name] >= change_cutoff)) & (df[PV_column_name] >= significance_cutoff),['cutoff']] = f"⬆{str(sigUp_count)}"
    df.loc[((df[FC_column_name] <= -change_cutoff)) & (df[PV_column_name] >= significance_cutoff),['cutoff']] = f"⬇{str(sigDown_count)}"
    markers = {"BM": "p", "BC": "o"}
  
    VP = sns.scatterplot(x=FC_column_name,
                        y="-10log10(comb_PV)",
                        data=df,
                        legend=True,
                        palette=custom_pal,
                        hue='cutoff',
                        s = 200,
                        alpha=0.9,
                        edgecolor="black",
                        linewidth=0.8,
                        hue_order = [f"⬆{str(sigUp_count)}",f"━{str(no_change_total)}",f"⬇{str(sigDown_count)}"],
                        markers = markers,
                        style=style)
  
    plt.legend(loc=1, prop={'size':20},title=None,title_fontsize=20,markerscale=2)
    sns.despine(top=True, right=True, left=False, bottom=False, offset=None, trim=False)
    plt.savefig(rf'{output_file_destination}\Figures\{grouping}_{comparison}_{fractions}_primary_VP.svg',format="svg",transparent=True)
  
    return(VP)
  ###################################################################################################################################
  E2vE3_primary_PVFC_df = pd.read_csv(rf'{output_file_destination}\primary_PVFC\{grouping}_E2vE3_primary_PVFC.csv').set_index('Accession')#.filter(regex='Fold').rename(columns={'Fold_change':'E2vE3_Fold_change'})
  E4vE3_primary_PVFC_df = pd.read_csv(rf'{output_file_destination}\primary_PVFC\{grouping}_E4vE3_primary_PVFC.csv').set_index('Accession')#.filter(regex='Fold').rename(columns={'Fold_change':'E4vE3_Fold_change'})

  plotVP(E2vE3_primary_PVFC_df,
             plot_title='Proteins',
             FC_column_name='Fold_change',
             PV_column_name='(-10)log10(BH)',
             fractions='BCM',
             comparison='E2vE3',
             style=None)
  
  plotVP(E4vE3_primary_PVFC_df,
             plot_title='Proteins',
             FC_column_name='Fold_change',
             PV_column_name='(-10)log10(BH)',
             fractions='BCM',
             comparison='E4vE3',
             style=None)
  
for group in group_dict:
  all_genotype_groupings(grouping=group)


# In[49]:


### Take a break here to get a new enrichment file. Base it after the shared proteins in the All Genotype fold changes file for your group


# In[9]:


### Add this, the ID mapping can stay the same I suppose, the enrichment analysis will change with each new "grouping"

protein_to_gene_list = r"E:\Old_Mice_KI\V6.2 Old Data Analysis\String_Ontology_Stats\idmapping_2025_08_25.tsv" # This is the proteins from All Genotypes Comparisons, imported to Uniprot and converted to Gene Name

#8/28/25 AD2103
enrichment_analysis = r"E:\Young VS Old\AD2103\enrichment.all (31).tsv"# This is the proteins from All Genotypes Comparisons input into String, and the ontologies generated from that analysis to whole genome
 #8/28/25 AD2103


# In[10]:


# This is the newer String_conc_analysis

import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=pd.errors.SettingWithCopyWarning)

def group_ontology_abn(grouping=None):
  def string_conc_analysis(comparison = None):
    # # Prepare the dataframe with the fold changes for each protein in each comparison
    comparison_DF = pd.read_csv(rf'{output_file_destination}\\primary_PVFC\\{grouping}_{comparison}_primary_PVFC.csv').set_index('Accession').rename(columns={'Fold_change':f'{comparison}_Fold_change', '-10log10(comb_PV)':'Log_Combined_Pval'}).filter(regex=f'{comparison}|Log_Combined_Pval')
  
    # Create a list that contains the protein ID used to match the protein names in the String output
    protein_list = comparison_DF.index.to_list()
    for position,protein in enumerate(protein_list):
      protein = protein.split('|')[0]
      protein_list[position] = protein
  
    comparison_DF['Accession'] = protein_list
  
    comparison_DF = comparison_DF.set_index('Accession')
  
    # full_comparison_DF = full_comparison_DF[[f'{comparison}_Fold_change','Protein_ID','Accession']].dropna()
    full_comparison_DF = comparison_DF.dropna()
   # full_comparison_DF.to_csv(rf'{output_file_destination}\{grouping}_{comparison}_full_comparison_DF.csv')
  
    STRING_ID_MAP = pd.read_csv(f'{protein_to_gene_list}', sep='\t').rename(columns={'From':'Accession','To':'Protein_ID'}) 
    STRING_ID_MAP = STRING_ID_MAP.sort_values(by='Accession')
    STRING_ID_MAP = STRING_ID_MAP.drop_duplicates('Accession').set_index('Accession')
    full_comparison_DF = pd.concat([full_comparison_DF,STRING_ID_MAP],axis=1).dropna()

    # Read string DB output CSV
    string_annot = pd.read_csv(enrichment_analysis,sep='\t',encoding='cp1252') #Don't usually need the encoding part  encoding='cp1252'  #8/28/25 AD2103
    ontologies_of_interest = ['GO Process','GO Function','GO Component','KEGG','Reactome','WikiPathways','AD_Ont']
    string_annot = string_annot.loc[string_annot['#category'].isin(ontologies_of_interest)].reset_index(drop=True)
    string_annot['matching proteins in your network (labels)'] = string_annot['matching proteins in your network (labels)'][:].str.split(r',')
  
    string_annot['Ontology_coverage (%)'] = string_annot['observed gene count']/string_annot['background gene count']
    string_annot = string_annot.loc[string_annot['Ontology_coverage (%)'] >= 0.250,]
  
    string_annot[f'{comparison}'] = None
    string_annot[f'measurement_count'] = None
    string_annot[f'sig_proteins_in_ont'] = None
    string_annot[f'sig_proteins_count'] = None
  
    # Create a dataframe column that contains all protein fold changes from the ontology
    #string_annot[f'{comparison}']=pd.Series(dtype='object')
     #### Drop Nan values so that protein_list in the while loops do not have a Type error
    string_annot = string_annot.dropna(subset=['matching proteins in your network (labels)']).reset_index(drop=True)
      
    counter = 0
    while counter < len(string_annot.index):
      protein_list = string_annot.loc[counter,'matching proteins in your network (labels)']
      protein_in_ontology = full_comparison_DF.loc[full_comparison_DF['Protein_ID'].isin(protein_list)]
      string_annot[f'{comparison}'][counter] = (protein_in_ontology[f'{comparison}_Fold_change'].values.tolist())
      string_annot.loc[counter,f'measurement_count'] = len((protein_in_ontology[f'{comparison}_Fold_change'].values.tolist()))
      counter += 1
  
    # Create a column with a list of proteins that have significant change in concentration
    sig_proteins = full_comparison_DF.loc[full_comparison_DF['Log_Combined_Pval'] > np.log10(p_val_alpha)*-10, ]  ## V6 Change Ariel
  
    counter = 0
    while counter < len(string_annot.index):
  
      protein_list = string_annot.loc[counter,'matching proteins in your network (labels)']
      sig_protein_in_ontology = sig_proteins.loc[sig_proteins['Protein_ID'].isin(protein_list)].index.to_list()
      string_annot[f'sig_proteins_in_ont'][counter] = sig_protein_in_ontology
      string_annot.loc[counter,f'sig_proteins_count'] = len(sig_protein_in_ontology)
      counter += 1
  
    ### Create a column with a list of proteins that have significant change in concentration
      
    string_annot[f'sig_proteins_ont_coverage'] = string_annot['sig_proteins_count']/string_annot['background gene count']
  
    # Create a column for average ontology fold change and p-value calculated from all protein fold changes.
    string_annot[f'{comparison}_PV_from_Ontology_FC'] = None
    string_annot[f'{comparison}_Avg_Ontology_logFC'] = None
  
    # Use a one-sample t-test for fold changes in the ontology (log2(FC) != 1) and calculate FC average for the ontology
    counter = 0
  
    while counter < len(string_annot.index):
      if len(string_annot[f'{comparison}'][counter]) > 1:
        string_annot.loc[counter,f'{comparison}_Avg_Ontology_logFC'] = np.nanmean(string_annot[f'{comparison}'][counter])  #Ariel changed to nanmean from mean
        string_annot.loc[counter,f'{comparison}_PV_from_Ontology_FC'] = st.ttest_1samp((string_annot[f'{comparison}'][counter]), 0 , nan_policy='omit', alternative='two-sided')[1] #V6.1 Change Ariel 0 instead of 1 since FC Log2
        counter += 1
      else:
        counter += 1
  
    # Log transform FCs and PVs
    string_annot[f'{comparison}_log_PV'] = np.log10(string_annot[f'{comparison}_PV_from_Ontology_FC'].astype(float))*-10
    string_annot[f'{comparison}_log_FC'] = (string_annot[f'{comparison}_Avg_Ontology_logFC'].astype(float)) # Removed *10 V6 Change. Basically Avg_Ontology_logFC the same column
  
    string_annot = string_annot.dropna(subset=[f'{comparison}_log_PV'])
    string_annot = string_annot.sort_values(by=f'{comparison}_PV_from_Ontology_FC')
    string_annot = string_annot.drop_duplicates(subset=['term ID'], keep='first')
    
    Ontology_Comparison = string_annot
  
    ###  Calculate BH P-value correction
    def performBH_correction(input_df,alpha=None,col_name=None,comparison=None):
        rejected, pvals_corrected = fdrcorrection(input_df[f'{comparison}{col_name}'],alpha=alpha,method='indep',is_sorted=False)
        input_df['Significant'] = rejected
        input_df['FDR-adjusted'] = pvals_corrected
        input_df['(-10)log10(BH)'] = np.log10(input_df['FDR-adjusted'].astype(float))*-10
        return(input_df)
  
    Ontology_Comparison = performBH_correction(string_annot,comparison=f'{comparison}',alpha=p_val_alpha,col_name="_PV_from_Ontology_FC")
      
    Ontology_Comparison.to_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_{comparison}_SDB_Concentration_Stats.csv')
  
    return(Ontology_Comparison)
  
  string_E2vE3_conc_df = string_conc_analysis(comparison='E2vE3')
  string_E4vE3_conc_df = string_conc_analysis(comparison='E4vE3')
  
  ###### Creating an Ontology Volcano Plot
  #There is currently no cutoff for log FC
  
  colors = ['#306998','#646464','#FFD43B']
  custom_pal = sns.color_palette(colors)
  
  change_cutoff = Onto_FC
  
  def plotVP(input_df, plot_title=None, FC_column_name=None, PV_column_name=None,
             fractions=None, comparison=None, style=None):
  
      df = input_df.copy()
      
      plt.figure(figsize=(10, 10))
      
      custom_params = {'axes.linewidth': 3}
      
      sns.set(style='ticks', context='paper',font='sans-serif', font_scale=1, color_codes=True,rc=custom_params)
      
      plt.axvline(x=change_cutoff, ymin=0, ymax=1, linestyle=':',color='gray')
      plt.axvline(x=-change_cutoff, ymin=0, ymax=1, linestyle=':',color='gray')
      plt.axhline(y=significance_cutoff, xmin=0, xmax=1, linestyle=':',color='gray')
      plt.xlabel("log2(fold change)", fontweight ='bold', size=20)
      plt.ylabel("-10Log(BH-corrected p-value)", fontweight ='bold',size=20)
      plt.title(f'{plot_title} {grouping}',fontsize=30)
      plt.tick_params(axis='both', which='major', labelsize=15,length = 5,color = 'black',width =3)
      #plt.xlim(-4,4)
      
      df['cutoff'] = 0
      sigUp = df.loc[(df['Significant']==True) & (df[FC_column_name] > change_cutoff),'cutoff'] = 1
      sigDown = df.loc[(df['Significant']==True) & (df[FC_column_name] < -change_cutoff), 'cutoff'] = -1
  
      sigUp_count = (df['cutoff']==1).sum()
      sigDown_count = (df['cutoff']==-1).sum()
      no_change_total = (len(df)) - (sigUp_count + sigDown_count)
   
      markers = {"BM": "p", "BC": "o"}
      cutoff_labels = {1: f"Sig Up ({sigUp_count})",
                       0: f"Not Sig ({no_change_total})",
                       -1: f"Sig Down ({sigDown_count})"}
      df['cutoff_label'] = df['cutoff'].map(cutoff_labels)
      hue_order = [cutoff_labels[1], cutoff_labels[0], cutoff_labels[-1]]
  
      VP = sns.scatterplot(x=FC_column_name, y=PV_column_name, data=df, legend=True,
                        palette=custom_pal, hue='cutoff_label', s = 150, alpha=0.9,
                        edgecolor="black", linewidth=0.8, hue_order = hue_order,
                        markers = markers, style=style)
      
      plt.legend(loc=1, prop={'size':20},title=None,title_fontsize=20,markerscale=2)
      sns.despine(top=True, right=True, left=False, bottom=False, offset=None, trim=False)
      plt.savefig(rf'{output_file_destination}\Figures\{grouping}_{comparison}_Abn_Ontology_VP.svg',format="svg",transparent=True)
     # df.to_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_{comparison}_VP_SDB_Concentration_Stats.csv')
      
      return(VP)
  
  E2vE3_SDB_ONTO = pd.read_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_E2vE3_SDB_Concentration_Stats.csv')
  E4vE3_SDB_ONTO = pd.read_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_E4vE3_SDB_Concentration_Stats.csv')
  
  plotVP(E2vE3_SDB_ONTO,
             plot_title='E2vE3 Ontologies',
             FC_column_name='E2vE3_log_FC',
             PV_column_name='(-10)log10(BH)',
             fractions='',
             comparison='E2vE3',
             style=None)
  plotVP(E4vE3_SDB_ONTO,
             plot_title='E4vE3 Ontologies',
             FC_column_name='E4vE3_log_FC',
             PV_column_name='(-10)log10(BH)',
             fractions='',
             comparison='E4vE3',
             style=None)
for group in group_dict:
  group_ontology_abn(grouping=group)


# In[11]:


import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=pd.errors.SettingWithCopyWarning)
def create_rate_grouping(grouping=None):
  def create_Rate_DF(comparison= None):
  
    #protein_ID_guide = pd.read_csv(f'{protein_to_gene_list}').set_index('Accession')
    protein_ID_guide = pd.read_csv(f'{protein_to_gene_list}', sep='\t').rename(columns={'From':'Accession','To':'Protein_ID'})
    protein_ID_guide = protein_ID_guide.sort_values(by='Accession')
    protein_ID_guide = protein_ID_guide.drop_duplicates('Accession').set_index('Accession')
    # Create dataframes for rates in each isoform
    a2_df = pd.DataFrame()
    a2v3_df = pd.DataFrame()
    a4_df = pd.DataFrame()
    a4v3_df = pd.DataFrame()
  
    # Where are the Rate files located
    where_are_the_files = rf'{output_file_destination}\Calculated_Rates'
    os.chdir(where_are_the_files)
    all_file_names = [i for i in glob.glob('*.{}'.format('tsv'))]
  
    full_bkg_df = pd.DataFrame()
    #### Filter each rate file and create allele specific dataframes
    for dataSet in all_file_names:
      fileName = dataSet.strip('.tsv')
      print(f'This is the filename: {fileName}')
      comp=fileName[0:5]
      TR_df = pd.read_csv(dataSet,sep='\t').set_index('analyte_id').filter(regex='Combined|group_name')
      TR_df = TR_df.fillna(0)
      TR_df = TR_df.loc[TR_df['Combined uniques'].astype(int) > 1,]
      TR_df = TR_df.loc[TR_df['Combined rate'] != 'Insufficient times',]
      TR_df = TR_df.loc[TR_df['Combined rate'] != 'value could not be determined',]
      TR_df = TR_df.loc[TR_df['Combined rate'] != 'No Isotope Envelopes Agree',] ## New July 31
      #TR_df = TR_df.loc[TR_df['Combined rate'].astype(float) > 0,]
      TR_df = TR_df.loc[TR_df['Combined R2'].astype(float) > 0.6,]
      TR_df = TR_df.filter(regex='rate$|group')
      code = group_dict[grouping]
      TR_df = TR_df[TR_df["group_name"].str.contains(code, na=False)]
      TR_df.to_csv(rf'{output_file_destination}\Calculated_Rates\_{grouping}_{comp}_TR_df.csv')
  
      allele = re.findall(r'E\dvE3', fileName)[0] #Took out M\d
      TR_df = TR_df.rename(columns={'Combined rate' : f'{allele}_comb_rate'}) #This is messed up because it isnt E2 anymore, it is E2v3
  
        #### Separate out the rows by membrane, cytosol, female, or male ####
      key = group_dict[grouping]
      TR_df = TR_df[TR_df['group_name'].str.contains(key,regex=True)]
      if allele == 'E2vE3':
        a2_df = TR_df[TR_df['group_name'].str.contains(r'\w+_\dv3_E2',regex=True)] ##This is working!! Woohoo
        a2_df = a2_df.rename(columns={'E2vE3_comb_rate':'E2'})
        a2v3_df = TR_df[TR_df['group_name'].str.contains(r'\w+_\dv3_E3',regex=True)]
        a2v3_df = a2v3_df.rename(columns={'E2vE3_comb_rate':'E3_E2v3'})
      
      elif allele == 'E4vE3':
        a4_df = TR_df[TR_df['group_name'].str.contains(r'\w+_\dv3_E4',regex=True)] ##This is working!! Woohoo
        a4_df = a4_df.rename(columns={'E4vE3_comb_rate':'E4'})
        a4v3_df = TR_df[TR_df['group_name'].str.contains(r'\w+_\dv3_E3',regex=True)]
        a4v3_df = a4v3_df.rename(columns={'E4vE3_comb_rate':'E3_E4v3'})
  
    # # Calculate the average rate for each protein from the different rate files
    a2_df['E2'] = a2_df['E2'].astype(float)
       
       ## Drop Group_name which differentiates male and female, because I cannot merge the files when the index repeats ##
    a2_df = a2_df.drop('group_name',axis=1)
    a2_df['E2'] = np.log2(a2_df['E2'])
    a2_df = a2_df.groupby(by='analyte_id',as_index=True).mean()
   # a2_std = np.std(np.log2(a2_df['E2']))
  
    a2v3_df['E3_E2v3'] = a2v3_df['E3_E2v3'].astype(float)
    a2v3_df = a2v3_df.drop('group_name',axis=1)
    a2v3_df['E3_E2v3'] = np.log2(a2v3_df['E3_E2v3'])
    a2v3_df = a2v3_df.groupby(by='analyte_id',as_index=True).mean()
   # a2v3_std = np.std(np.log2(a2v3_df['E3_E2v3']))
  
    a4v3_df['E3_E4v3'] = a4v3_df['E3_E4v3'].astype(float)
    a4v3_df = a4v3_df.drop('group_name',axis=1)
    a4v3_df['E3_E4v3'] = np.log2(a4v3_df['E3_E4v3'])
    a4v3_df = a4v3_df.groupby(by='analyte_id',as_index=True).mean()
   # a4v3_std = np.std(np.log2(a4v3_df['E3_E4v3']))
  
    a4_df['E4'] = a4_df['E4'].astype(float)
    a4_df = a4_df.drop('group_name',axis=1)
    #a4_std = np.std(np.log2(a4_df['E4']))  #This variable is not called, if we decide to call it later, call it before the data is log2
    a4_df['E4'] = np.log2(a4_df['E4'])
    a4_df = a4_df.groupby(by='analyte_id',as_index=True).mean()
  
    # Create a dataframe with all the rates and
    protein_ID_guide = protein_ID_guide.reset_index().rename(columns={'Accession':'analyte_id'}).set_index('analyte_id')
    
   # display(a2_df,a2v3_df,a4v3_df,a4_df,protein_ID_guide)
    all_rates = pd.concat([a2_df,a2v3_df,a4v3_df,a4_df,protein_ID_guide],axis=1)
  
    # Create comparison specific dataframes
    E2vE3_rates_df = pd.concat([a2_df,a2v3_df,protein_ID_guide],axis=1).dropna()
    E4vE3_rates_df = pd.concat([a4_df,a4v3_df,protein_ID_guide],axis=1).dropna()
  
    # Calculate fold change
    E2vE3_rates_df['E2vE3_rate_FC'] = ((E2vE3_rates_df['E2'] - E2vE3_rates_df['E3_E2v3']) )
    E4vE3_rates_df['E4vE3_rate_FC'] = ((E4vE3_rates_df['E4'] - E4vE3_rates_df['E3_E4v3']) )
  
    # Concatenate the the comparison dataframes
    Rate_FC_DF = pd.concat([E2vE3_rates_df['E2vE3_rate_FC'],E4vE3_rates_df['E4vE3_rate_FC'],protein_ID_guide],axis=1)
    norm = Rate_FC_DF.plot.density(figsize=(10, 10),)
    plt.title('Rate Fold Change Density Plot')
    plt.xlim(-6,6)
  
    Rate_FC_DF.to_csv(rf'{output_file_destination}\Rate_FC_DF\{grouping}_Full_Rate_FC_DF.csv')
  
  
    Rate_FC_df = Rate_FC_DF.copy()
    scaled_RDF = Rate_FC_df.filter(regex='rate')  ## This is added to see what happens if we don't do autoscaling
    #Rate_FC_df = Rate_FC_df.filter(regex=f'{comparison}|ID').dropna()
       
    #def auto_scaling(df,e1,e2):
        #return(df)
  
    #scaled_RDF = auto_scaling(Rate_FC_df,e1='E4vE3',e2='E2vE3').filter(regex='rate')
    return(scaled_RDF)
  
  
  full_Rate_FC_df = create_Rate_DF(comparison=None)
  #full_Rate_FC_df.to_csv(rf'{output_file_destination}\Rate_FC_DF\{grouping}_Scaled_Rate_FC_DF.csv')
  
  def ontology_calculating(df, comparison = None):
      STRING_ID_MAP = pd.read_csv(protein_to_gene_list, sep='\t').rename(columns={'From':'Accession','To':'Protein_ID'})
      STRING_ID_MAP = STRING_ID_MAP.sort_values(by='Accession')
      STRING_ID_MAP = STRING_ID_MAP.drop_duplicates('Accession').set_index('Accession')
      
      scaled_RDF =df.copy()
      
      scaled_RDF = pd.concat([scaled_RDF,STRING_ID_MAP],axis=1).dropna()
  
      def filter_by_comparison(df, comparison=None):   ## 153-162 copied from V4.4Y ##
          protein_id_col = df[['Protein_ID']]
          comparison_cols = df.filter(regex=comparison)
          comparison_cols = comparison_cols.dropna()
          full_Rate_FC_df = pd.concat([protein_id_col, comparison_cols], axis=1)
          #display(comparison_cols)
          return full_Rate_FC_df
      
      full_Rate_FC_df = filter_by_comparison(scaled_RDF, comparison=comparison).copy(deep=True)#.filter(regex = 'Protein').filter(regex = comparison)
      #display(full_Rate_FC_df)
      
      # Format the string file to create readable proteins lists for each ontology
      string_annot = pd.read_csv(enrichment_analysis,sep='\t',encoding='cp1252')  #Ariel, or maybe I need to do f'{enrichment_analysis}'  #AD2103 8/28/2025
      ontologies_of_interest = ['GO Process','GO Function','GO Component','KEGG','Reactome','WikiPathways','AD_Ont']
      string_annot = string_annot.loc[string_annot['#category'].isin(ontologies_of_interest)].reset_index(drop=True)
      string_annot['matching proteins in your network (labels)'] = string_annot['matching proteins in your network (labels)'][:].str.split(r',')
      
      string_annot['Ontology_coverage (%)'] = string_annot['observed gene count']/string_annot['background gene count']
      string_annot = string_annot.loc[string_annot['Ontology_coverage (%)'] >= 0.25,]
      
    #  ontologies_of_interest = ['GO Process','GO Function','GO Component','KEGG','Reactome','WikiPathways']
    #  string_annot = string_annot.loc[string_annot['#category'].isin(ontologies_of_interest)].reset_index(drop=True)
      string_annot[[f'{comparison}_Rate']] = None
      #print('This is the string_annot')
      #display(string_annot)
        ### Drop Nan values so that protein_list in the while loops do not have a Type error
      string_annot = string_annot.dropna(subset=['matching proteins in your network (labels)']).reset_index(drop=True)  #V6.2 Change
      
      # Create a dataframe column that contains all protein fold changes from the ontology
      counter = 0
      while counter < len(string_annot.index):
        protein_list = string_annot.loc[counter,'matching proteins in your network (labels)'] #V6.2 change
        protein_in_ontology = full_Rate_FC_df.loc[full_Rate_FC_df['Protein_ID'].isin(protein_list)]
        string_annot[f'{comparison}_Rate'][counter] = (protein_in_ontology[f'{comparison}_rate_FC'].dropna()).values.tolist()
        counter += 1
        #print('This is protein in ontology, how can I get what the ontology actually is')
        #print(protein_list)
        #display(protein_in_ontology)
      
      # Create a column for average ontology fold change and p-value calculated from all protein fold changes.
      counter = 0
      string_annot[f'{comparison}_PV_from_Ontology_Rate_FC'] = None
      string_annot[f'{comparison}_PV_from_Ontology_Rate_FC'] = None
      
      string_annot[f'{comparison}_Avg_Ontology_Rate_FC'] = None
      string_annot[f'{comparison}_Avg_Ontology_Rate_FC'] = None
      
      # Use a one-sample t-test for fold changes in the ontology (FC != 0) and calculate FC average for the ontology
      counter = 0
      while counter < len(string_annot.index):
        if len(string_annot[f'{comparison}_Rate'][counter]) > 2:
          data = string_annot.at[counter, f'{comparison}_Rate']
          string_annot.loc[counter,f'{comparison}_PV_from_Ontology_Rate_FC'] = st.ttest_1samp((string_annot[f'{comparison}_Rate'][counter]), 0 , nan_policy='omit', alternative='two-sided')[1]
          string_annot.loc[counter,f'{comparison}_Avg_Ontology_Rate_FC'] = np.mean(string_annot[f'{comparison}_Rate'][counter])
          counter += 1
        else:
          counter += 1
      
      rate_string_analysis = string_annot.copy()
      
      rate_string_analysis[f'{comparison}_Rate_log_PV'] = np.log10(rate_string_analysis[f'{comparison}_PV_from_Ontology_Rate_FC'].astype(float))*-10
      rate_string_analysis[f'{comparison}_Rate_log_FC'] = (rate_string_analysis[f'{comparison}_Avg_Ontology_Rate_FC'].astype(float))
      
      rate_string_analysis = rate_string_analysis.dropna(subset=[f'{comparison}_Rate_log_PV'])
      rate_string_analysis = rate_string_analysis.sort_values(by=f'{comparison}_PV_from_Ontology_Rate_FC')
      #display(rate_string_analysis)
      Rate_String_Analysis = rate_string_analysis
      #rate_string_analysis.to_csv(rf'{output_file_destination}\String_Ontology_Stats\{comparison}_Rate_String.csv')
  
      def performBH_correction(input_df,alpha=None,col_name=None,comparison=None):
        rejected, pvals_corrected = fdrcorrection(input_df[f'{comparison}{col_name}'],alpha=alpha,method='indep',is_sorted=False)
       # print(f'rejected: {rejected}, pvals_corrected {pvals_corrected}')
        input_df['Significant'] = rejected
        input_df['FDR-adjusted'] = pvals_corrected
        input_df['(-10)log10(BH)'] = np.log10(input_df['FDR-adjusted'].astype(float))*-10
        return(input_df)
  
      Ontology_Comparison = performBH_correction(rate_string_analysis,comparison=f'{comparison}',alpha=p_val_alpha,col_name="_PV_from_Ontology_Rate_FC")
  
     # display(rate_string_analysis)
      #Rate_String_Analysis = performBH_correction(rate_string_analysis)
  
      Rate_String_Analysis.to_csv(rf'{output_file_destination}\String_Ontology_Stats\{grouping}_{comparison}_SDB_Rate_Stats.csv') ##AD2103 8/2/2025
  
      return(rate_string_analysis)
  
  
  rate_string_analysis_E2 = ontology_calculating(full_Rate_FC_df, comparison = "E2vE3")
  rate_string_analysis_E4 = ontology_calculating(full_Rate_FC_df, comparison = "E4vE3")
  
  #display(rate_string_analysis_E2)
  
  
  ###### Creating an Ontology Volcano Plot ##########################################################################################
  #There is currently no cutoff for log FC
  
  colors = ['#306998','#646464','#FFD43B']
  custom_pal = sns.color_palette(colors)
  
  change_cutoff = Onto_FC
  
  def plotVP(input_df, plot_title=None, FC_column_name=None, PV_column_name=None,
             fractions=None, comparison=None, style=None):
  
      df = input_df.copy()
      
      plt.figure(figsize=(10, 10))
      
      custom_params = {'axes.linewidth': 3}
      
      sns.set(style='ticks', context='paper',font='sans-serif', font_scale=1, color_codes=True,rc=custom_params)
      
      plt.axvline(x=change_cutoff, ymin=0, ymax=1, linestyle=':',color='gray')
      plt.axvline(x=-change_cutoff, ymin=0, ymax=1, linestyle=':',color='gray')
      plt.axhline(y=significance_cutoff, xmin=0, xmax=1, linestyle=':',color='gray')
      plt.xlabel("log2(fold change)", fontweight ='bold', size=20)
      plt.ylabel("-10Log(p-value)", fontweight ='bold',size=20)
      plt.title(f'{plot_title}',fontsize=30)
      plt.tick_params(axis='both', which='major', labelsize=15,length = 5,color = 'black',width =3)
      #plt.xlim(-4,4)
      
      df['cutoff'] = 0
      sigUp = df.loc[(df['Significant']==True) & (df[FC_column_name] > change_cutoff),'cutoff'] = 1
      sigDown = df.loc[(df['Significant']==True) & (df[FC_column_name] < -change_cutoff), 'cutoff'] = -1
  
      sigUp_count = (df['cutoff']==1).sum()
      sigDown_count = (df['cutoff']==-1).sum()
      no_change_total = (len(df)) - (sigUp_count + sigDown_count)
   
      markers = {"BM": "p", "BC": "o"}
      cutoff_labels = {1: f"Sig Up ({sigUp_count})",
                       0: f"Not Sig ({no_change_total})",
                       -1: f"Sig Down ({sigDown_count})"}
      df['cutoff_label'] = df['cutoff'].map(cutoff_labels)
      hue_order = [cutoff_labels[1], cutoff_labels[0], cutoff_labels[-1]]
  
      VP = sns.scatterplot(x=FC_column_name, y=PV_column_name, data=df, legend=True,
                        palette=custom_pal, hue='cutoff_label', s = 150, alpha=0.9,
                        edgecolor="black", linewidth=0.8, hue_order = hue_order,
                        markers = markers, style=style)
      
      plt.legend(loc=1, prop={'size':20},title=None,title_fontsize=20,markerscale=2)
      sns.despine(top=True, right=True, left=False, bottom=False, offset=None, trim=False)
      plt.savefig(rf'{output_file_destination}\Figures\{grouping}_{comparison}_Rate_Ontology_VP.svg',format="svg",transparent=True)
     # df.to_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_{comparison}_VP_SDB_Rate_Stats.csv')
      
      return(VP)
  
  E2vE3_SDB_ONTO = pd.read_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_E2vE3_SDB_Rate_Stats.csv')
  E4vE3_SDB_ONTO = pd.read_csv(rf'{output_file_destination}//String_Ontology_Stats/{grouping}_E4vE3_SDB_Rate_Stats.csv')
  
  plotVP(E2vE3_SDB_ONTO,
             plot_title=f'E2vE3 {grouping} Ontologies Rate',
             FC_column_name='E2vE3_Rate_log_FC',
             PV_column_name='E2vE3_Rate_log_PV',
             fractions='',
             comparison='E2vE3',
             style=None)
  plotVP(E4vE3_SDB_ONTO,
             plot_title=f'E4vE3 {grouping} Ontologies Rate',
             FC_column_name='E4vE3_Rate_log_FC',
             PV_column_name='E4vE3_Rate_log_PV',
             fractions='',
             comparison='E4vE3',
             style=None)

for group in group_dict:
  create_rate_grouping(grouping=group)


# In[12]:


# This code concatenates the rate string analysis and the concentration string analysis
def turnover_grouping(grouping=None):
  def create_RNC_DF(comparison=None):
    import pandas as pd
    ### Read the concentration SBD analysis
    dtype_spec = {'observed gene count': 'float', 'background gene count': 'float'}  
    SDB_conc_Stats = pd.read_csv(rf'{output_file_destination}/String_Ontology_Stats/{grouping}_{comparison}_SDB_Concentration_Stats.csv', dtype=dtype_spec,low_memory=False)
    ### Ensure numeric columns, coercing invalid values to NaN
    SDB_conc_Stats['observed gene count'] = pd.to_numeric(SDB_conc_Stats['observed gene count'], errors='coerce')
    SDB_conc_Stats['background gene count'] = pd.to_numeric(SDB_conc_Stats['background gene count'], errors='coerce')
  
    SDB_conc_Stats['Ontology_coverage (%)'] = SDB_conc_Stats['observed gene count']/SDB_conc_Stats['background gene count']
    SDB_conc_Stats = SDB_conc_Stats.set_index('term ID').filter(regex='E\dvE\d_log_FC|term.description|PV|labels|observed|BH|coverage|sig').rename(columns={f'{comparison}' : f'{comparison}_FCs',f'{comparison}_log_FC' : f'{comparison}_Conc_log_FC','(-10)log10(BH)':'Abn_(-10)log10(BH)'})
  
    # Read the Rate SBD analysis
    SDB_rate_Stats = pd.read_csv(f'{output_file_destination}/String_Ontology_Stats/{grouping}_{comparison}_SDB_Rate_Stats.csv').rename(columns={'(-10)log10(BH)':'Rate_(-10)log10(BH)'})
    SDB_rate_Stats = SDB_rate_Stats.set_index('term ID').filter(regex=f'{comparison}_Rate_log_FC|category|BH')
    SDB_rate_Stats[f'{comparison}_Rate_log_FC'] = SDB_rate_Stats[f'{comparison}_Rate_log_FC']
  
    # Combined the Concentration and Rate SDB analysis
    SDB_conc_Stats.index[SDB_conc_Stats.index.duplicated()]
    SDB_rate_Stats.index[SDB_rate_Stats.index.duplicated()]
    RnC_Df = pd.merge(SDB_conc_Stats,SDB_rate_Stats,on='term ID',how='inner').dropna()
    RnC_Df = RnC_Df.rename(columns={'observed gene count':'Ontology Protein Count'})
    RnC_Df["term description (Count)"] = (RnC_Df['term description']).astype(str) + " " +"(" + (RnC_Df['Ontology Protein Count'].astype(int)).astype(str) + ")"
    display(RnC_Df)
    RnC_Df = RnC_Df.filter(regex='E\dvE\d_log_FC|term.description.|labels|observed|PV|BH|coverage|log_FC|count|category|sig')
  
    RnC_Df = RnC_Df.rename(columns={f'sig_proteins_in_ont':f'{comparison}_sig_proteins_in_ont'})
    RnC_Df = RnC_Df.rename(columns={f'sig_proteins_count':f'{comparison}_sig_proteins_count'})
    display(RnC_Df)
    RnC_Df = RnC_Df[['#category',
                    'term description (Count)',
                    f'{comparison}_Conc_log_FC',
                    f'{comparison}_Rate_log_FC',
                    f'{comparison}_log_PV',  #V6 P-value change here
                    f'Abn_(-10)log10(BH)',
                    f'Rate_(-10)log10(BH)',
                    'Ontology_coverage (%)',
                    'matching proteins in your network (labels)',
                    f'{comparison}_sig_proteins_in_ont',
                    f'{comparison}_sig_proteins_count']]
  
    display(RnC_Df)
    return(RnC_Df)
  
  RnC_Df_for_lists_E2vE3 = create_RNC_DF(comparison='E2vE3')
  #RnC_Df_for_lists_E2vE3.to_csv(f'{output_file_destination}\String_Ontology_Stats\{grouping}_E2vE3_Rate_Abn_SDB.csv')
  RnC_Df_for_lists_E4vE3 = create_RNC_DF(comparison='E4vE3')
  #RnC_Df_for_lists_E4vE3.to_csv(f'{output_file_destination}\String_Ontology_Stats\{grouping}_E4vE3_Rate_Abn_SDB.csv')
  #RnC_Df_for_lists_E4vE2 = create_RNC_DF(comparison='E4vE2')
  
  ##########################################################################################################################
  # Combines the Rate and Abundance Ontology data for Turnover Analysis
  
  import pandas as pd
  
  def turnover_det(col,comparison=None):
      # Abundance First
      
      if col[f'{comparison}_Conc_log_FC'] > 0 and col[f'{comparison}_Rate_log_FC'] >0:
          turnover = 'Inc Syn'
      elif col[f'{comparison}_Conc_log_FC'] < 0 and col[f'{comparison}_Rate_log_FC'] >0:
          turnover = 'Inc Deg'
      elif col[f'{comparison}_Conc_log_FC'] > 0 and col[f'{comparison}_Rate_log_FC'] < 0:
          turnover = 'Dec Deg'
      elif col[f'{comparison}_Conc_log_FC'] < 0 and col[f'{comparison}_Rate_log_FC'] < 0:
          turnover = 'Dec Syn'
      else:
          turnover = 'NaN'
      return turnover
  
  
  E2v3_Ont = RnC_Df_for_lists_E2vE3
  E4v3_Ont = RnC_Df_for_lists_E4vE3
  print(E2v3_Ont.columns)
  
  E2v3_Ont['Turnover'] = E2v3_Ont.apply(turnover_det,axis=1,args = ('E2vE3',))
  E2v3_Ont.to_csv(rf'{output_file_destination}\String_Ontology_Stats\{grouping}_E2vE3_Ont_Turnover.csv')
  
  E4v3_Ont['Turnover'] = E4v3_Ont.apply(turnover_det,axis=1,args = ('E4vE3',))
  E4v3_Ont.to_csv(rf'{output_file_destination}\String_Ontology_Stats\{grouping}_E4vE3_Ont_Turnover.csv')
for group in group_dict:
  turnover_grouping(grouping=group)


# In[8]:


#@title
# colors = ['#646464','#306998','#FFD43B']

# Updated palette
colors = ['#2A5C82', '#A23E3E']
custom_pal = sns.color_palette(colors)

# colors = ['#00375F','#730707']
# custom_pal = sns.color_palette(colors)

def plot_Quadrants(input_df,
           plot_title=None,
           Conc_column_name=None,
           Rate_column_name=None,
           fractions=None,
           comparison=None,
           style=None,
           list_of_interest=None,
           Ontology_name=None):

  df = input_df.copy().filter(regex='log.FC|term|labels|observed|BH')  #V6 P-value change here
  plt.figure(figsize=(3,3))

  custom_params = {'axes.linewidth': 1}
  sns.set(style='ticks', context='paper', color_codes=True,rc=custom_params)
  # sns.set(style='ticks', context='paper', font_scale=1, color_codes=True,rc=custom_params)

  plt.axvline(x=0, ymin=0, ymax=1, linestyle=':',color='gray',linewidth=2)
  plt.axhline(y=0, xmin=0, xmax=1, linestyle=':',color='gray',linewidth=2)
  plt.xlabel("ΔConcentration (arb. unit)", fontweight ='bold', size=10)
  plt.ylabel("ΔRate (arb. unit)", fontweight ='bold',size=10)
  plt.title(f'{comparison} {grouping} Ontology Proteostasis Plot',fontweight ='bold',size=10, pad=5, wrap=False)
  plt.tick_params(axis='both', which='major', labelsize=10,length = 2,color = 'black',width =1)

  df["significance"] = "Insignificant"
  df.loc[(df[f'Abn_(-10)log10(BH)'] > np.log10(p_val_alpha)*-10), 'significance'] = "Significant"
  df.sort_values(by=f'Abn_(-10)log10(BH)',inplace=True)

  sig_len = len(df.loc[(df["significance"] == 'Significant'),])
  insig_len = len(df.loc[(df["significance"] == 'Insignificant'),])

  df["significance"] = f"Insignificant ({insig_len})"
  df.loc[(df[f'Abn_(-10)log10(BH)'] > np.log10(p_val_alpha)*-10), 'significance'] = f"Significant ({sig_len})"
  df.sort_values(by=f'Abn_(-10)log10(BH)',inplace=True)

  VP = sns.scatterplot(x=f'{comparison}_Conc_log_FC',
                      y=f'{comparison}_Rate_log_FC',
                      data=df,
                      legend=True,
                      palette=custom_pal,
                      # c='#00375F',
                      hue='significance',
                      s = 50,
                      alpha=0.7,
                      edgecolor="black",
                      linewidth=0.4,
                      hue_order = [f"Insignificant ({insig_len})",f"Significant ({sig_len})"],
                      style=style)

  plt.legend(loc=8, prop={'size':8},title_fontsize=10,markerscale=.75,borderpad=0.1,borderaxespad=-5, ncols=2)
  sns.despine(top=True, right=True, left=False, bottom=False, offset=None, trim=False)
  plt.savefig(f'{output_file_destination}/String_Ontology_Stats/{grouping}_{comparison}_Proteostasis_Plot.svg',format="svg",transparent=True, dpi=1200,bbox_inches='tight')

  plt.show()

  return(VP)

for grouping in group_dict:
  RnC_Df_for_lists_E2vE3 = pd.read_csv(rf'{output_file_destination}\String_Ontology_Stats\{grouping}_E2vE3_Ont_Turnover.csv')
  RnC_Df_for_lists_E4vE3 = pd.read_csv(rf'{output_file_destination}\String_Ontology_Stats\{grouping}_E4vE3_Ont_Turnover.csv')
  print(grouping)
  
  plot_Quadrants(RnC_Df_for_lists_E2vE3,
                plot_title='Rate vs Concentration',
                Conc_column_name=f'E2vE3_log_FC',
                Rate_column_name=f'E2vE3_Rate_log_FC',
                fractions=f'E2vE3',
                comparison=f'E2vE3',
                style=None,
                list_of_interest=None,
                Ontology_name=None)
  
  plot_Quadrants(RnC_Df_for_lists_E4vE3,
                plot_title='Rate vs Concentration',
                Conc_column_name=f'E4vE3_log_FC',
                Rate_column_name=f'E4vE3_Rate_log_FC',
                fractions=f'E4vE3',
                comparison=f'E4vE3',
                style=None,
                list_of_interest=None,
                Ontology_name=None)


# In[13]:


### Create Protein Level Turnover Files

def turnover_det(row, comparison=None):
    # Access values from the row using the comparison prefix
    fc = row[f'{comparison}_Fold_change']
    rate_fc = row[f'{comparison}_rate_FC']
    
    if fc > 0 and rate_fc > 0:
        return 'Inc Syn'
    elif fc < 0 and rate_fc > 0:
        return 'Inc Deg'
    elif fc > 0 and rate_fc < 0:
        return 'Dec Deg'
    elif fc < 0 and rate_fc < 0:
        return 'Dec Syn'
    else:
        return 'NC' # No Change or NaN

for group in group_dict:
    print(group)
    rate = pd.read_csv(rf'{output_file_destination}\Rate_FC_DF\{group}_Full_Rate_FC_DF.csv').rename(columns={"analyte_id":"Accession"})
    abn = pd.read_csv(rf'{output_file_destination}\All_Genotype_Fold_Changes\{group}_All_genotype_Fold_changes.csv')
    turnover = pd.merge(abn,rate,how='outer',on='Accession')
    
    # Use .apply with axis=1 to process row-by-row
    # We use a lambda to pass the 'comparison' argument into your function
    turnover['E2vE3_turnover'] = turnover.apply(
        lambda x: turnover_det(x, comparison='E2vE3'), 
        axis=1)
    turnover['E4vE3_turnover'] = turnover.apply(
      lambda x: turnover_det(x, comparison='E4vE3'), 
      axis=1)
    
    display(turnover.head())
    turnover.to_csv(rf'{output_file_destination}\Turnover\{group}_turnover.csv')

