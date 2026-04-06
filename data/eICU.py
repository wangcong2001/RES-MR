import pandas as pd
import os
import dill
import numpy as np
import json
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import BRICS
import argparse
import ipdb

def _norm_strip(s):
    return s.strip() if isinstance(s, str) else s

def _norm_upper_strip(s):
    return s.strip().upper() if isinstance(s, str) else s

def pat_process_eicu(pat_file):
    print("Processing Patient info...")
    pat_pd = pd.read_csv(pat_file, dtype={'patientunitstayid': int, 'age': str})
    pat_pd.rename(columns={
        'patientunitstayid': 'HADM_ID',
        'patienthealthsystemstayid': 'SUBJECT_ID',
        'gender': 'GENDER',
        'ethnicity': 'ETHNICITY',
        'hospitaladmitoffset': 'ADMITTIME'
    }, inplace=True)

    def process_age(age_str):
        if pd.isna(age_str) or age_str == '': return 0
        if '>' in age_str: return 90
        try: return int(age_str)
        except: return 0
            
    pat_pd['AGE'] = pat_pd['age'].apply(process_age)
    pat_pd['GENDER'] = pat_pd['GENDER'].fillna('Unknown')
    pat_pd['ETHNICITY'] = pat_pd['ETHNICITY'].fillna('Unknown')
    pat_pd = pat_pd[['SUBJECT_ID', 'HADM_ID', 'GENDER', 'AGE', 'ETHNICITY']]
    pat_pd.drop_duplicates(inplace=True)
    return pat_pd

def history_process_eicu(admission_drug_file, allergy_file, pat_pd):
    print("Processing History (Notes alternative)...")
    
                     
    adm_drug = pd.read_csv(admission_drug_file, usecols=['patientunitstayid', 'drugname'])
    adm_drug.rename(columns={'patientunitstayid': 'HADM_ID'}, inplace=True)
    adm_drug['drugname'] = adm_drug['drugname'].fillna('').apply(_norm_strip)
    adm_drug = adm_drug[adm_drug['drugname'] != '']
    adm_drug_text = adm_drug.groupby('HADM_ID')['drugname'].apply(
        lambda x: "Prior to admission, the patient was taking: " + ", ".join(set(x)) + "."
    ).reset_index(name='history_meds')

               
    allergy = pd.read_csv(allergy_file, usecols=['patientunitstayid', 'drugname'])
    allergy.rename(columns={'patientunitstayid': 'HADM_ID'}, inplace=True)
    allergy['drugname'] = allergy['drugname'].fillna('').apply(_norm_strip)
    allergy = allergy[allergy['drugname'] != '']
    allergy_text = allergy.groupby('HADM_ID')['drugname'].apply(
        lambda x: "Patient has recorded allergies to: " + ", ".join(set(x)) + "."
    ).reset_index(name='history_allergies')

    history_pd = pat_pd[['HADM_ID', 'SUBJECT_ID']].drop_duplicates()
    history_pd = history_pd.merge(adm_drug_text, on='HADM_ID', how='left')
    history_pd = history_pd.merge(allergy_text, on='HADM_ID', how='left')
    
    history_pd['history_meds'] = history_pd['history_meds'].fillna("No prior medication history recorded.")
    history_pd['history_allergies'] = history_pd['history_allergies'].fillna("No known allergies recorded.")
    history_pd['discharge_summary'] = history_pd['history_allergies'] + "\n" + history_pd['history_meds']
    
    return history_pd[['SUBJECT_ID', 'HADM_ID', 'discharge_summary']]



def med_process_eicu(med_file, pat_pd, db2name_file):
    print("Processing Medications (Tiered Optimization)...")
    
    med_pd = pd.read_csv(med_file, usecols=['patientunitstayid', 'drugname'])
    med_pd.rename(columns={'patientunitstayid': 'HADM_ID', 'drugname': 'DRUG_NAME'}, inplace=True)
    med_pd = med_pd.merge(pat_pd[['HADM_ID', 'SUBJECT_ID']], on='HADM_ID', how='inner')
    
    med_pd['DRUG_NAME'] = med_pd['DRUG_NAME'].astype(str).apply(_norm_upper_strip)
    med_pd.dropna(subset=['DRUG_NAME'], inplace=True)

    db_map = pd.read_csv(db2name_file)
    id2name = dict(zip(db_map['drugbank_id'], db_map['drug_name'].astype(str)))
    db_map['drug_name_upper'] = db_map['drug_name'].astype(str).apply(_norm_upper_strip)
    unique_meds['drugbank_id'] = unique_meds['DRUG_NAME'].apply(tiered_match)
    
    med_pd = med_pd.merge(unique_meds, on='DRUG_NAME', how='left')
    
    mapped = med_pd[med_pd['drugbank_id'].notna()]
    unique_ids = mapped['drugbank_id'].nunique()
    total_unique_raw = len(unique_meds)
    print(f"Total raw drugs: {total_unique_raw}")
    print(f"Mapping coverage (records): {len(mapped)/len(med_pd):.2%}")
    print(f"Mapped to Unique DBIDs: {unique_ids} (Original aim was diversity)")
    
    med_pd.dropna(subset=['drugbank_id'], inplace=True)
    
    med_pd['DRUG_NAME'] = med_pd['drugbank_id'].map(id2name)
    med_pd['DRUG_NAME'] = med_pd['DRUG_NAME'].astype(str).str.strip().str.title()
    
    med_pd.drop_duplicates(inplace=True)
    return med_pd


def diag_process_eicu(diag_file, pat_pd):
    print("Processing Diagnosis (using Names)...")
    diag_pd = pd.read_csv(diag_file, usecols=['patientunitstayid', 'diagnosisstring'])
    diag_pd.rename(columns={'patientunitstayid': 'HADM_ID', 'diagnosisstring': 'ICD_CODE'}, inplace=True)
    
    diag_pd = diag_pd.merge(pat_pd[['HADM_ID', 'SUBJECT_ID']], on='HADM_ID', how='inner')
    
    def process_diag_string(s):
        if pd.isna(s): return ""
        s = str(s).split('|')[-1]
        return s.strip().title()

    diag_pd['ICD_CODE'] = diag_pd['ICD_CODE'].apply(process_diag_string)
    
    diag_pd = diag_pd[diag_pd['ICD_CODE'] != '']
    diag_pd.dropna(inplace=True)
    diag_pd.drop_duplicates(inplace=True)
    
    return diag_pd

def procedure_process_eicu(treat_file, pat_pd):
    print("Processing Procedure (using Names)...")
    pro_pd = pd.read_csv(treat_file, usecols=['patientunitstayid', 'treatmentstring'])
    pro_pd.rename(columns={'patientunitstayid': 'HADM_ID', 'treatmentstring': 'ICD_CODE'}, inplace=True)
    
    pro_pd = pro_pd.merge(pat_pd[['HADM_ID', 'SUBJECT_ID']], on='HADM_ID', how='inner')
    
    def process_proc_string(s):
        if pd.isna(s): return ""
        s = str(s).split('|')[-1]
        return s.strip().title()

    pro_pd['ICD_CODE'] = pro_pd['ICD_CODE'].apply(process_proc_string)
    
    pro_pd = pro_pd[pro_pd['ICD_CODE'] != '']
    pro_pd.dropna(inplace=True)
    pro_pd.drop_duplicates(inplace=True)
    
    return pro_pd


def combine_process(med_pd, diag_pd, pro_pd, history_pd):
    med_key = med_pd[['SUBJECT_ID', 'HADM_ID']].drop_duplicates()
    diag_key = diag_pd[['SUBJECT_ID', 'HADM_ID']].drop_duplicates()
    pro_key = pro_pd[['SUBJECT_ID', 'HADM_ID']].drop_duplicates()
    hist_key = history_pd[['SUBJECT_ID', 'HADM_ID']].drop_duplicates()
    
    combined_key = med_key.merge(diag_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')\
                          .merge(pro_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')\
                          .merge(hist_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')

    diag_pd = diag_pd.merge(combined_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')
    med_pd = med_pd.merge(combined_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')
    pro_pd = pro_pd.merge(combined_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')
    history_pd = history_pd.merge(combined_key, on=['SUBJECT_ID', 'HADM_ID'], how='inner')

    diag_pd = diag_pd.groupby(['SUBJECT_ID','HADM_ID'])['ICD_CODE'].unique().reset_index()
    pro_pd = pro_pd.groupby(['SUBJECT_ID','HADM_ID'])['ICD_CODE'].unique().reset_index().rename(columns={'ICD_CODE':'PRO_CODE'})
    med_pd = med_pd.groupby(['SUBJECT_ID','HADM_ID'])['drugbank_id'].unique().reset_index()
    
    med_pd['drugbank_id'] = med_pd['drugbank_id'].map(list)
    pro_pd['PRO_CODE'] = pro_pd['PRO_CODE'].map(list)
    diag_pd['ICD_CODE'] = diag_pd['ICD_CODE'].map(list)

    data = diag_pd.merge(med_pd, on=['SUBJECT_ID', 'HADM_ID'], how='inner')\
                  .merge(pro_pd, on=['SUBJECT_ID', 'HADM_ID'], how='inner')
    
    visit_counts = data.groupby("SUBJECT_ID")["HADM_ID"].nunique()
    valid_subjects = visit_counts[visit_counts >= 2].index
    data = data[data["SUBJECT_ID"].isin(valid_subjects)].reset_index(drop=True)
    
    data = data.merge(history_pd, on=['SUBJECT_ID', 'HADM_ID'], how='left')
    
    return data


class Voc(object):
    def __init__(self):
        self.idx2word = {}
        self.word2idx = {}
    def add_sentence(self, sentence):
        for word in sentence:
            if word not in self.word2idx:
                self.idx2word[len(self.word2idx)] = word
                self.word2idx[word] = len(self.word2idx)


def create_str_token_mapping(df, vocabulary_file, med_name2idx_file, drugbank2name_file):
    diag_voc = Voc()
    med_voc = Voc()
    pro_voc = Voc()
    for index, row in df.iterrows():
        diag_voc.add_sentence(row["ICD_CODE"])
        med_voc.add_sentence(row['drugbank_id'])
        pro_voc.add_sentence(row["PRO_CODE"])
    
    dill.dump(obj={"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": pro_voc}, file=open(vocabulary_file, "wb"))
    
    med_v = med_voc.word2idx
    med_word2name = pd.read_csv(drugbank2name_file)
    med_word2name['drug_name'] = med_word2name['drug_name'].astype(str).str.strip().str.title()
    med_map = dict(zip(med_word2name['drugbank_id'], med_word2name['drug_name']))
    
    med_name2idx = {}
    for db_id, idx in med_v.items():
        if db_id in med_map:
            med_name2idx[med_map[db_id]] = idx
            
    with open(med_name2idx_file, 'w') as f:
        json.dump(med_name2idx, f, indent=4)
        
    return diag_voc, med_voc, pro_voc


def db2SMILES_process(drugbankinfo_file, med_voc=None):
    drug_info = pd.read_csv(drugbankinfo_file, usecols=['drugbank_id', 'moldb_smiles'])
    drug_info.drop_duplicates(inplace=True)
    drug_info.dropna(axis=0, inplace=True)
    drug_info.moldb_smiles = drug_info.moldb_smiles.map(lambda x: [x])
    if med_voc is not None:
        valid_ids = list(med_voc.idx2word.values())
        drug_info = drug_info[drug_info['drugbank_id'].isin(valid_ids)]
    return dict(zip(drug_info['drugbank_id'], drug_info['moldb_smiles']))


class PatientWeight():
    def __init__(self, data):
        icd_counts_diag = data['ICD_CODE'].apply(pd.Series).stack().value_counts()
        weight_diag = 1/icd_counts_diag
        norm_effi = (icd_counts_diag * weight_diag).values.sum() / icd_counts_diag.values.sum()
        weight_diag = weight_diag / norm_effi
        self.weight_diag_df = pd.DataFrame({'Count': weight_diag.values}, index=weight_diag.index)

        icd_counts_pro = data['PRO_CODE'].apply(pd.Series).stack().value_counts()
        weight_pro = 1/icd_counts_pro
        norm_effi = (icd_counts_pro * weight_pro).values.sum() / icd_counts_pro.values.sum()
        weight_pro = weight_pro / norm_effi
        self.weight_pro_df = pd.DataFrame({'Count': weight_pro.values}, index=weight_pro.index)

    def get(self, visit):
        weight_diag = self.weight_diag_df.loc[visit['ICD_CODE']].values if len(visit['ICD_CODE'])>0 else np.array([0])
        weight_pro = self.weight_pro_df.loc[visit['PRO_CODE']].values if len(visit['PRO_CODE'])>0 else np.array([0])
        weight = np.concatenate((weight_diag, weight_pro), axis=0)
        return np.mean(weight) if len(weight) > 0 else 0


def create_patient_record(data, diag_voc, med_voc, pro_voc, record_file):
    get_weight = PatientWeight(data)
    records = [] 
    for subject_id in data['SUBJECT_ID'].unique():
        item_df = data[data['SUBJECT_ID'] == subject_id]
        patient = []
        for index, row in item_df.iterrows():
            admission = []
            admission.append([diag_voc.word2idx[i] for i in row['ICD_CODE'] if i in diag_voc.word2idx])
            admission.append([pro_voc.word2idx[i] for i in row['PRO_CODE'] if i in pro_voc.word2idx])
            admission.append([med_voc.word2idx[i] for i in row['drugbank_id'] if i in med_voc.word2idx])
            visit_weight = get_weight.get(row)
            admission.append(visit_weight)
            patient.append(admission)
        records.append(patient)
    return records


def get_ddi_matrix(records, med_voc, ddi_file, ehr_adj_file, ddi_adv_file):
    med_voc_size = len(med_voc.idx2word)
    
                       
    ehr_adj = np.zeros((med_voc_size, med_voc_size))
    for patient in records:
        for adm in patient:
            med_set = adm[2]
            for i, med_i in enumerate(med_set):
                for j, med_j in enumerate(med_set):
                    if j<=i:
                        continue
                    ehr_adj[med_i, med_j] = 1
                    ehr_adj[med_j, med_i] = 1
    dill.dump(ehr_adj, open(ehr_adj_file, 'wb'))  
    
    ddi_df = pd.read_csv(ddi_file)
    
    ddi_adj = np.zeros((med_voc_size,med_voc_size))
    ddi_adj_syn = np.zeros((med_voc_size,med_voc_size))
    for index, row in ddi_df.iterrows():
             
        drug1 = row['drug1']
        drug2 = row['drug2']
        type = row['type']
        if type in [112, 73, 41, 29, 23, 63, 98, 95, 111]:
            if drug1 in med_voc.word2idx.keys() and drug2 in med_voc.word2idx.keys():
                ddi_adj[med_voc.word2idx[drug1], med_voc.word2idx[drug2]] = 1
                ddi_adj[med_voc.word2idx[drug2], med_voc.word2idx[drug1]] = 1
        elif type == 9:
            if drug1 in med_voc.word2idx.keys() and drug2 in med_voc.word2idx.keys():
                ddi_adj_syn[med_voc.word2idx[drug1], med_voc.word2idx[drug2]] = 1
                ddi_adj_syn[med_voc.word2idx[drug2], med_voc.word2idx[drug1]] = 1
    print('#ddi_pairs:', ddi_adj.sum(), '#synergistic_pairs:', ddi_adj_syn.sum())
    dill.dump(ddi_adj, open(ddi_adv_file, 'wb')) 

    return ddi_adj, ddi_adj_syn


def cal_ddi_rate_score(records, ddi_adj):
    all_cnt = 0
    dd_cnt = 0
    for patient in records:
        for adm in patient:
            med_set = adm[2]
            for i, med_i in enumerate(med_set):
                for j, med_j in enumerate(med_set):
                    if j <= i:
                        continue
                    all_cnt += 1
                    if ddi_adj[med_i, med_j] == 1 or ddi_adj[med_j, med_i] == 1:
                        dd_cnt += 1
    ddi_rate_score = dd_cnt / all_cnt if all_cnt > 0 else 0 
    print(f'{ddi_rate_score=}')
    return ddi_rate_score


def get_ddi_mask(db2SMILES, med_voc, mask_file, substruct_file):
    fraction = []
    for k, v in med_voc.idx2word.items():
        tempF = set()
        try:
            SMILES = db2SMILES[v][0]
        except:
            fraction.append(tempF)
            continue
        try:
            m = BRICS.BRICSDecompose(Chem.MolFromSmiles(SMILES))
            for frac in m:
                tempF.add(frac)
        except:
            pass
        fraction.append(tempF)
    fracSet = []
    for i in fraction:
        fracSet += i
    fracSet = list(set(fracSet)) 

    ddi_matrix = np.zeros((len(med_voc.idx2word), len(fracSet)))
    for i, fracList in enumerate(fraction):
        for frac in fracList:
            ddi_matrix[i, fracSet.index(frac)] = 1
    dill.dump(ddi_matrix, open(mask_file, "wb"))
    dill.dump(fracSet, open(substruct_file, 'wb'))
    return ddi_matrix, fracSet

def process_data4LLM_eicu(data, pat_pd, vocabulary_file, db2name_file):
    voc = dill.load(open(vocabulary_file, 'rb'))
    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    
    med_map = pd.read_csv(db2name_file)
    med_map['drug_name'] = med_map['drug_name'].astype(str).str.strip().str.title()
    med_db2name = dict(zip(med_map['drugbank_id'], med_map['drug_name']))
    
    data4LLM = []
    for _, row in data.iterrows():
        subject_id = row['SUBJECT_ID']
        hadm_id = row['HADM_ID']
        pat_info = pat_pd[pat_pd['HADM_ID'] == hadm_id].iloc[0]
        
        diag_names = row['ICD_CODE'] 
        pro_names = row['PRO_CODE']
        drug_dbs = row['drugbank_id']
        
        diag_ids = [diag_voc.word2idx.get(c) for c in diag_names if c in diag_voc.word2idx]
        pro_ids = [pro_voc.word2idx.get(c) for c in pro_names if c in pro_voc.word2idx]
        drug_ids = [med_voc.word2idx.get(c) for c in drug_dbs if c in med_voc.word2idx]
        
        drug_names_str = [med_db2name.get(d, d) for d in drug_dbs]

        data4LLM.append([
            subject_id, hadm_id, pat_info['GENDER'], pat_info['AGE'], pat_info['ETHNICITY'],
            diag_names, pro_names, drug_names_str, 
            diag_ids, pro_ids, drug_ids,
            row['discharge_summary']
        ])
    
    columns = ['SUBJECT_ID', 'HADM_ID', 'GENDER', 'AGE', 'ETHNICITY',
               'diagnose', 'procedure', 'drug_name', 'diag_id', 'pro_id', 'drug_id', 'notes_discharge_summary']
    return pd.DataFrame(data4LLM, columns=columns)

def statistics(data):
    print("\n" + "="*20 + " STATISTICS " + "="*20)
    print(f"#patients {data['SUBJECT_ID'].nunique()}")
    print(f"#clinical events {len(data)}")
    
    diag = data["ICD_CODE"].values
    med = data['drugbank_id'].values
    pro = data["PRO_CODE"].values
    
    unique_diag = set([j for i in diag for j in list(i)])
    unique_med = set([j for i in med for j in list(i)])
    unique_pro = set([j for i in pro for j in list(i)])
    
    print(f"#diagnosis {len(unique_diag)}")
    print(f"#med {len(unique_med)}")
    print(f"#procedure {len(unique_pro)}")
    
    avg_diag, avg_med, avg_pro, max_diag, max_med, max_pro = 0,0,0,0,0,0
    cnt = 0
    max_visit = 0
    avg_visit = 0
    
    subject_ids = data['SUBJECT_ID'].unique()
    for subject_id in subject_ids:
        item_data = data[data['SUBJECT_ID'] == subject_id]
        visit_cnt = len(item_data)
        avg_visit += visit_cnt
        if visit_cnt > max_visit: max_visit = visit_cnt
        
        for index, row in item_data.iterrows():
            cnt += 1
            x = list(row["ICD_CODE"])
            y = list(row['drugbank_id'])
            z = list(row["PRO_CODE"])
            
            avg_diag += len(x)
            avg_med += len(y)
            avg_pro += len(z)
            
            if len(x) > max_diag: max_diag = len(x)
            if len(y) > max_med: max_med = len(y)
            if len(z) > max_pro: max_pro = len(z)
            
    print(f"#avg of visits {avg_visit/len(subject_ids):.2f}")
    print(f"#avg of diagnoses {avg_diag/cnt:.2f}")
    print(f"#avg of medicines {avg_med/cnt:.2f}")
    print(f"#avg of procedures {avg_pro/cnt:.2f}")
    print(f"#max of diagnoses {max_diag}")
    print(f"#max of medicines {max_med}")
    print(f"#max of procedures {max_pro}")
    print(f"#max of visit {max_visit}")


if __name__ == '__main__':
    dataset = 'eicu'
    data_path = f'./input/eicu/' 
    output_dir = os.path.join('./output/', dataset)
    os.makedirs(output_dir, exist_ok=True)
    
    med_file = os.path.join(data_path, "medication.csv")
    diag_file = os.path.join(data_path, "diagnosis.csv")
    treatment_file = os.path.join(data_path, "treatment.csv")
    pat_file = os.path.join(data_path, "patient.csv")
    adm_drug_file = os.path.join(data_path, "admissionDrug.csv")
    allergy_file = os.path.join(data_path, "allergy.csv")
    
    drugbank2name_file = 'input/drugbank2name.csv'
    drugbankinfo_file = 'input/drugbank_drugs_info.csv'
    ddi_file = 'input/ddi_data_all.csv'

    data_file = os.path.join(output_dir, 'data_eicu.csv')
    vocabulary_file = os.path.join(output_dir, 'voc_final.pkl')
    med_name2idx_file = os.path.join(output_dir, 'med_name2idx.json')        
    records_file = os.path.join(output_dir, 'records_final.pkl')        
    ddi_adv_file = os.path.join(output_dir, 'ddi_A_final.pkl')        
    ehr_adj_file = os.path.join(output_dir, 'ehr_adj_final.pkl')        
    ddi_mask_file = os.path.join(output_dir, 'ddi_mask_H.pkl')        
    substruct_file = os.path.join(output_dir, 'substructure_smiles.pkl')        
    db2SMILES_file = os.path.join(output_dir, 'db2SMILES.pkl')
    data4LLM_file = os.path.join(output_dir, 'data4LLM.csv')

    print("-" * 10, "processing dataset: ", dataset, "-" * 10)
    pat_pd = pat_process_eicu(pat_file)
    history_pd = history_process_eicu(adm_drug_file, allergy_file, pat_pd)
    med_pd = med_process_eicu(med_file, pat_pd, drugbank2name_file)
    diag_pd = diag_process_eicu(diag_file, pat_pd)
    pro_pd = procedure_process_eicu(treatment_file, pat_pd)
    data = combine_process(med_pd, diag_pd, pro_pd, history_pd)
    data.to_csv(data_file, index=None)
    diag_voc, med_voc, pro_voc = create_str_token_mapping(data, vocabulary_file, med_name2idx_file, drugbank2name_file)
    print("Vocabulary & med_name2idx obtained.")
    db2SMILES = db2SMILES_process(drugbankinfo_file, med_voc)
    dill.dump(db2SMILES, open(db2SMILES_file, 'wb'))
    records = create_patient_record(data, diag_voc, med_voc, pro_voc, records_file)
    ddi_adj, _ = get_ddi_matrix(records, med_voc, ddi_file, ehr_adj_file, ddi_adv_file)
    get_ddi_mask(db2SMILES, med_voc, ddi_mask_file, substruct_file)
    cal_ddi_rate_score(records, ddi_adj)
    data4LLM = process_data4LLM_eicu(data, pat_pd, vocabulary_file, drugbank2name_file)
    data4LLM.to_csv(data4LLM_file, index=None)
    statistics(data)