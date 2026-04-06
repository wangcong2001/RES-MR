import pandas as pd
import os
import dill
import numpy as np
import json
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import BRICS
import ipdb


def _norm_strip(s):
    if isinstance(s, str):
        return s.strip()
    return s

def _norm_upper_strip(s):
    if isinstance(s, str):
        return s.strip().upper()
    return s

def _norm_title_from_any(s):
    if isinstance(s, str):
        return s.strip().title()
    return s


def med_process(med_file):
    med_pd = pd.read_csv(med_file, header=0, dtype={"ndc": "category", "gsn": "category"},
                         names=[column.lower() for column in pd.read_csv(med_file, nrows=0).columns])
    med_pd['drug_type'] = med_pd['drug_type'].map(_norm_upper_strip)
    med_pd = med_pd[med_pd['drug_type'] == 'MAIN']
    med_pd.drop(index=med_pd[med_pd["ndc"] == "0"].index, axis=0, inplace=True)
    med_pd.fillna(method='pad', inplace=True)
    med_pd.dropna(inplace=True)
    med_pd.drop_duplicates(inplace=True)
    med_pd.sort_values(by=["subject_id", "hadm_id"], inplace=True)
    med_pd = med_pd.reset_index(drop=True)
    med_pd = med_pd.drop_duplicates()
    med_pd = med_pd.reset_index(drop=True)
    med_pd['ndc'] = med_pd['ndc'].astype(str).map(_norm_strip)

    return med_pd

def db2SMILES_process(drugbankinfo_file, med_voc=None):
    drug_info = pd.read_csv(drugbankinfo_file, usecols=['drugbank_id', 'moldb_smiles'])
    drug_info.drop_duplicates(inplace=True)
    drug_info= drug_info.dropna(axis=0)
    drug_info.moldb_smiles = drug_info.moldb_smiles.map(lambda x: [x])
    if med_voc is not None:
        valid_drugbank_ids = list(med_voc.idx2word.values())
        mask = drug_info['drugbank_id'].isin(valid_drugbank_ids)
        drug_info = drug_info[mask]
    db2smiles = dict(zip(drug_info['drugbank_id'], drug_info['moldb_smiles']))
    return db2smiles

                    
def codeMapping2db(med_pd):
    ndc2db = pd.read_csv(ndc2db_file, dtype={'ndc': 'category'}, names=[column.lower() for column in pd.read_csv(ndc2db_file, nrows=0).columns])
    ndc2db['ndc'] = ndc2db['ndc'].astype(str).map(_norm_strip)
    med_pd['ndc'] = med_pd['ndc'].astype(str).map(_norm_strip).map(lambda x: x[:-2])
    med_pd = med_pd.merge(ndc2db, on=['ndc'])

    med_pd.drop(columns=['ndc'], inplace=True)
    med_pd = med_pd.drop_duplicates().reset_index(drop=True)
    return med_pd

            
def process_visit_lg2(med_pd):
    a = (
        med_pd[["subject_id", "hadm_id"]]
        .groupby(by="subject_id")["hadm_id"]
        .unique()
        .reset_index()
    )
    a["hadm_id_Len"] = a["hadm_id"].map(lambda x: len(x))
    a = a[a["hadm_id_Len"] > 1]
    return a

def filter_K_most_med(med_pd, K=200):
    med_count = med_pd.groupby(by=['drugbank_id']).size().reset_index().rename(columns={0:'count'}).sort_values(by=['count'],ascending=False).reset_index(drop=True)
    med_pd = med_pd[med_pd['drugbank_id'].isin(med_count.loc[:K, 'drugbank_id'])]

    return med_pd.reset_index(drop=True)

def diag_process(diag_file):
    diag_pd = pd.read_csv(diag_file, header=0, names=[column.lower() for column in pd.read_csv(diag_file, nrows=1).columns])
    if "icd_code" in diag_pd.columns:
        diag_pd.rename(columns={'icd_code':'icd_code'}, inplace=True)
    diag_pd['icd_code'] = diag_pd['icd_code'].astype(str).map(_norm_upper_strip)
    diag_pd.dropna(inplace=True)
    diag_pd.drop_duplicates(inplace=True)
    diag_pd.sort_values(by=["subject_id", "hadm_id"], inplace=True)
    diag_pd = diag_pd.reset_index(drop=True)

    return diag_pd

def procedure_process(procedure_file):
    pro_pd = pd.read_csv(procedure_file, dtype={"icd_code": "category"}, header=0,
                         names=[column.lower() for column in pd.read_csv(procedure_file, nrows=1).columns])
    if "icd_code" in pro_pd.columns:
        pro_pd.rename(columns={'icd_code':'icd_code'}, inplace=True)
    pro_pd['icd_code'] = pro_pd['icd_code'].astype(str).map(_norm_upper_strip)
    pro_pd.drop_duplicates(inplace=True)
    pro_pd.sort_values(by=["subject_id", "hadm_id", "seq_num"], inplace=True)
    pro_pd.drop(columns=["seq_num"], inplace=True)
    pro_pd.drop_duplicates(inplace=True)
    pro_pd.reset_index(drop=True, inplace=True)

    return pro_pd


def notes_process(note_file):
    print("Processing notes...")
    
    usecols = [
        "subject_id", "hadm_id", "charttime", "note_type", "text"
    ]
    
    dtypes = {
        "subject_id": "int", 
        "hadm_id": "int",
        "charttime": "str",
        "note_type": "str",
        "text": "str"
    }
    
    notes = pd.read_csv(note_file, header=0, usecols=usecols, dtype=dtypes)
    notes = notes[notes['note_type'] == 'DS'].copy()
    notes.dropna(subset=["subject_id", "hadm_id", "text"], inplace=True)
    
                    
    print("Extracting key entities from text...")
    extracted_cols = notes["text"]
    extracted_cols.columns = ["gender_NOTE", "CHIEF_COMPLAINT", "ALLERGIES"]
    
    notes = pd.concat([notes, extracted_cols], axis=1)

    def join_unique(x):
        valid_items = [str(i) for i in x if i is not None and str(i).strip() != '']
        return "; ".join(sorted(set(valid_items)))
    notes_pd = notes.groupby(["subject_id", "hadm_id"]).agg({
        "CHIEF_COMPLAINT": join_unique,
        "ALLERGIES": join_unique
    }).reset_index()

    notes_pd["CHIEF_COMPLAINT"].replace("", "Unknown", inplace=True)
    notes_pd["ALLERGIES"].replace("", "No Known Allergies", inplace=True)
    
    notes_pd['discharge_summary'] = (
        "Chief Complaint: " + notes_pd["CHIEF_COMPLAINT"] + "\n" +
        "Allergies: " + notes_pd["ALLERGIES"]
    )
    notes_pd = notes_pd[['subject_id', 'hadm_id', 'discharge_summary']]
    return notes_pd


def filter_K_diag(diag_pd, K=5):
    origin_len = len(diag_pd)

    diag_count = diag_pd.value_counts('icd_code')
    diag_pd = diag_pd[diag_pd['icd_code'].isin(diag_count[diag_count>K].index)]
    diag_pd = diag_pd.reset_index(drop=True)
    new_len = len(diag_pd)
    print('filter diagnosis with less than {} occurrences: {} -> {}'.format(K, origin_len, new_len))
    filter_flag = (origin_len != new_len)
    return diag_pd, filter_flag


def filter_K_pro(pro_pd, K=5):
    origin_len = len(pro_pd)

    pro_count = pro_pd.value_counts('icd_code')
    pro_pd = pro_pd[pro_pd['icd_code'].isin(pro_count[pro_count>K].index)]
    pro_pd = pro_pd.reset_index(drop=True)
    new_len = len(pro_pd)
    print('filter procedure with less than {} occurrences: {} -> {}'.format(K, origin_len, new_len))
    filter_flag = (origin_len != new_len)
    return pro_pd, filter_flag


def get_patient_info(admmisions_file, patients_file):
    admmisions_pd = pd.read_csv(admmisions_file, header=0, dtype={"hadm_id": "int"},
                                names=[column.lower() for column in pd.read_csv(admmisions_file, nrows=1).columns])
    patients_pd = pd.read_csv(patients_file, header=0, dtype={"subject_id": "int", "hadm_id": "int"},
                                names=[column.lower() for column in pd.read_csv(patients_file, nrows=1).columns])
    patient_info = admmisions_pd.merge(patients_pd, on=['subject_id'], how='inner')
    patient_info['admittime'] = pd.to_datetime(patient_info['admittime'])
    patient_info['age'] = patient_info['anchor_age']
    patient_info.loc[patient_info['age'] > 90, 'age'] = 90

    patient_info["gender"] = patient_info["gender"].replace({"F": "female", "M": "male"})

    patient_info = patient_info[['subject_id', 'hadm_id', 'gender', 'age', 'admittime']]
    patient_info.drop_duplicates(inplace=True)
    patient_info.sort_values(by=["subject_id", "admittime"], inplace=True)
    patient_info = patient_info.reset_index(drop=True)
    return patient_info


def process_data4LLM(data, diag_dict_file, procedure_dict_file, drugbank2name_file, vocabulary_file, notes_pd):
    patient_info = get_patient_info(admissions_file, patients_file)
    data = data.merge(patient_info, on=['subject_id', 'hadm_id'], how='inner')
    data.sort_values(by=['subject_id', 'admittime'], inplace=True)
    diag_dict = pd.read_csv(diag_dict_file, header=0)
    pro_dict = pd.read_csv(procedure_dict_file, header=0)
    med_dict = pd.read_csv(drugbank2name_file, header=0)
    
    diag_dict['icd_code'] = diag_dict['icd_code'].astype(str).map(_norm_upper_strip)
    pro_dict['icd_code']  = pro_dict['icd_code'].astype(str).map(_norm_upper_strip)
    med_dict['drugbank_id'] = med_dict['drugbank_id'].astype(str).map(_norm_strip)

    diag_icd2name = dict(zip(diag_dict['icd_code'], diag_dict['long_title']))
    pro_icd2name = dict(zip(pro_dict['icd_code'], pro_dict['long_title']))
    med_db2name = dict(zip(med_dict['drugbank_id'], med_dict['drug_name']))

    voc = dill.load(open(vocabulary_file, 'rb'))
    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    diag_icd2id, pro_icd2id, med_db2id = diag_voc.word2idx, pro_voc.word2idx, med_voc.word2idx

    data4LLM = []
    note_count = 0 
    for _, row in data.iterrows():
        subject_id = row['subject_id']
        hadm_id = row['hadm_id']
        gender = row['gender']
        age = row['age']
        admittime = row['admittime']
        discharge_summary = row['discharge_summary']
        diag_codes = [ _norm_strip(x) for x in row['icd_code'] ]
        pro_codes  = [ _norm_strip(x) for x in row['pro_code'] ]
        drug_dbs   = [ _norm_strip(x) for x in row['drugbank_id'] ]
        diag_names = [diag_icd2name.get(code, '') for code in diag_codes]
        pro_names = [pro_icd2name.get((code), '') for code in pro_codes]
        drug_names = [med_db2name.get(code, '') for code in drug_dbs]
        full_diag_ids_and_names = [(diag_icd2id.get(code), diag_name) for code, diag_name in zip(diag_codes, diag_names) if diag_name != '']
        full_pro_ids_and_names = [(pro_icd2id.get(code), pro_name) for code, pro_name in zip(pro_codes, pro_names) if pro_name != '']
        full_drug_ids_and_names = [(med_db2id.get(code), drug_name) for code, drug_name in zip(drug_dbs, drug_names) if drug_name != '']

        diag_ids, diag_names = (list(t) for t in zip(*full_diag_ids_and_names)) if full_diag_ids_and_names else ([], [])
        pro_ids, pro_names = (list(t) for t in zip(*full_pro_ids_and_names)) if full_pro_ids_and_names else ([], [])
        drug_ids, drug_names = (list(t) for t in zip(*full_drug_ids_and_names)) if full_drug_ids_and_names else ([], [])
        data4LLM.append([
            subject_id, hadm_id, gender, age, admittime,
            diag_names, pro_names, drug_names,
            diag_ids, pro_ids, drug_ids,
            diag_codes, pro_codes, drug_dbs,
            discharge_summary
        ])

    columns = [
        'subject_id', 'hadm_id', 'gender', 'age', 'admittime',
        'diagnose', 'procedure', 'drug_name',
        'diag_id', 'pro_id', 'drug_id',
        'diag_code', 'pro_code', 'drug_code',
        'notes_discharge_summary'
    ]
    
    print(f'#records filtered out explicitly inside loop: {note_count} / {len(data4LLM) + note_count}')
    return pd.DataFrame(data4LLM, columns=columns)


def combine_process(med_pd, diag_pd, pro_pd, notes_pd):
    filter_flag = True
    while filter_flag:
        med_pd_key = med_pd[["subject_id", "hadm_id"]].drop_duplicates()
        diag_pd_key = diag_pd[["subject_id", "hadm_id"]].drop_duplicates()
        pro_pd_key = pro_pd[["subject_id", "hadm_id"]].drop_duplicates()
        combined_key = med_pd_key.merge(
            diag_pd_key, on=["subject_id", "hadm_id"], how="inner"
        )
        combined_key = combined_key.merge(
            pro_pd_key, on=["subject_id", "hadm_id"], how="inner"
        )
        diag_pd = diag_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
        med_pd = med_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
        pro_pd = pro_pd.merge(combined_key, on=['subject_id', 'hadm_id'], how='inner')
        filter_flag = False
    diag_pd = diag_pd.groupby(by=['subject_id','hadm_id'])['icd_code'].unique().reset_index()  
    med_pd = med_pd.groupby(by=['subject_id', 'hadm_id'])['drugbank_id'].unique().reset_index()
    pro_pd = pro_pd.groupby(by=['subject_id','hadm_id'])['icd_code'].unique().reset_index().rename(columns={'icd_code':'pro_code'})  
    
    med_pd['drugbank_id'] = med_pd['drugbank_id'].map(lambda x: list(x))
    pro_pd['pro_code'] = pro_pd['pro_code'].map(lambda x: list(x))
    data = diag_pd.merge(med_pd, on=['subject_id', 'hadm_id'], how='inner')
    data = data.merge(pro_pd, on=['subject_id', 'hadm_id'], how='inner')
    data['drugbank_id_num'] = data['drugbank_id'].map(lambda x: len(x))
    data = data.merge(notes_pd, on=['subject_id', 'hadm_id'], how='left')
    data['discharge_summary'] = data['discharge_summary'].fillna("Chief Complaint: Unknown\nAllergies: Unknown")
    visit_counts = data.groupby("subject_id")["hadm_id"].nunique()
    valid_subjects = visit_counts[visit_counts >= 2].index
    print(f"Filtering patients with < 2 visits: {len(visit_counts)} -> {len(valid_subjects)} patients")
    data = data[data["subject_id"].isin(valid_subjects)].reset_index(drop=True)

    return data


def statistics(data):
    print("#patients ", data["subject_id"].unique().shape[0])
    print("#clinical events ", len(data))

    diag = data["icd_code"].values
    med = data['drugbank_id'].values
    pro = data["pro_code"].values

    unique_diag = set([j for i in diag for j in list(i)])
    unique_med = set([j for i in med for j in list(i)])
    unique_pro = set([j for i in pro for j in list(i)])

    print("#diagnosis ", len(unique_diag))
    print("#med ", len(unique_med))
    print("#procedure", len(unique_pro))

    (
        avg_diag,
        avg_med,
        avg_pro,
        max_diag,
        max_med,
        max_pro,
        cnt,
        max_visit,
        avg_visit,
    ) = [0 for i in range(9)]

    for subject_id in data["subject_id"].unique():
        item_data = data[data["subject_id"] == subject_id]
        visit_cnt = 0
        for index, row in item_data.iterrows():
            x, y, z = [], [], []
            visit_cnt += 1
            cnt += 1
            x.extend(list(row["icd_code"]))
            y.extend(list(row['drugbank_id']))
            z.extend(list(row["pro_code"]))
            avg_diag += len(x)
            avg_med += len(y)
            avg_pro += len(z)
            avg_visit += visit_cnt
            if len(x) > max_diag:
                max_diag = len(x)
            if len(y) > max_med:
                max_med = len(y)
            if len(z) > max_pro:
                max_pro = len(z)
        if visit_cnt > max_visit:
            max_visit = visit_cnt

    print(f'#avg of visits {avg_visit/ len(data["subject_id"].unique()):.2f}')
    print(f'#avg of diagnoses {avg_diag/ cnt:.2f}')
    print(f'#avg of medicines {avg_med/ cnt:.2f}')
    print(f'#avg of procedures {avg_pro/ cnt:.2f}')

    print("#max of diagnoses ", max_diag)
    print("#max of medicines ", max_med)
    print("#max of procedures ", max_pro)
    print("#max of visit ", max_visit)

                                    
class Voc(object):
    def __init__(self):
        self.idx2word = {}
        self.word2idx = {}

    def add_sentence(self, sentence):
        for word in sentence:
            if word not in self.word2idx:
                self.idx2word[len(self.word2idx)] = word
                self.word2idx[word] = len(self.word2idx)

                
def create_str_token_mapping(df):
    diag_voc = Voc()
    med_voc = Voc()
    pro_voc = Voc()

    for index, row in df.iterrows():
        diag_voc.add_sentence(row["icd_code"])
        med_voc.add_sentence(row['drugbank_id'])
        pro_voc.add_sentence(row["pro_code"])

    dill.dump(
        obj={"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": pro_voc},
        file=open(vocabulary_file, "wb"),
    )
    voc = dill.load(open(vocabulary_file, "rb"))
    med_v = voc['med_voc'].word2idx

    med_word2name = pd.read_csv(drugbank2name_file)
    med_map = dict(zip(med_word2name['drugbank_id'], med_word2name['drug_name']))
    med_name2idx = {med_map[db_id]: idx for db_id, idx in med_v.items()}

    with open(med_name2idx_file, 'w') as f:
        json.dump(med_name2idx, f, indent=4)
    return diag_voc, med_voc, pro_voc

class PatientWeight():
    def __init__(self, data):
        icd_counts_diag = data['icd_code'].apply(pd.Series).stack().value_counts()
        weight_diag = 1/icd_counts_diag

        norm_effi =  (icd_counts_diag * weight_diag).values.sum() / icd_counts_diag.values.sum()
        weight_diag = weight_diag / norm_effi

        self.weight_diag_df = pd.DataFrame({'Count': weight_diag.values}, index=weight_diag.index)

        icd_counts_pro = data['pro_code'].apply(pd.Series).stack().value_counts()
        weight_pro = 1/icd_counts_pro

        norm_effi =  (icd_counts_pro * weight_pro).values.sum() / icd_counts_pro.values.sum()
        weight_pro = weight_pro / norm_effi

        self.weight_pro_df = pd.DataFrame({'Count': weight_pro.values}, index=weight_pro.index)

    def get(self, visit):
        weight_diag = self.weight_diag_df.loc[visit['icd_code']].values
        weight_pro = self.weight_pro_df.loc[visit['pro_code']].values
                            
        weight = np.concatenate((weight_diag, weight_pro), axis=0)
        return np.mean(weight)

def create_patient_record(data, diag_voc, med_voc, pro_voc):
    get_weight = PatientWeight(data)
    records = []                                                           
    visit_weights = []
    for subject_id in data['subject_id'].unique():
        item_df = data[data['subject_id'] == subject_id]
        patient = []
        for index, row in item_df.iterrows():
            admission = []
            admission.append([diag_voc.word2idx[i] for i in row['icd_code']])
            admission.append([pro_voc.word2idx[i] for i in row['pro_code']])
            admission.append([med_voc.word2idx[i] for i in row['drugbank_id']])
            visit_weight = get_weight.get(row)
            visit_weights.append(visit_weight)
            admission.append(visit_weight)
            patient.append(admission)
        records.append(patient) 
    return records, visit_weights

                
def get_ddi_matrix(records, med_voc, ddi_file):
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
    dill.dump(ehr_adj, open(ehr_adjacency_file, 'wb'))  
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
    dill.dump(ddi_adj, open(ddi_adverse_file, 'wb')) 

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


def get_ddi_mask(db2SMILES, med_voc):
    fraction = []
    for k, v in med_voc.idx2word.items():
        tempF = set()
        SMILES = db2SMILES[v][0]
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
    return ddi_matrix, fracSet

dataset = 'mimic4'
data_path = f'data/input/'
output_dir = os.path.join('data/output/', dataset)
print("-" * 10, "processing dataset: ", dataset, "-" * 10)
if dataset == 'mimic4':
    med_file = os.path.join(data_path, dataset, "prescriptions.csv")
    diag_file = os.path.join(data_path, dataset, "diagnoses_icd.csv")
    procedure_file = os.path.join(data_path, dataset, "procedures_icd.csv")
    diag_dict_file = os.path.join(data_path, dataset, "d_icd_diagnoses.csv")
    procedure_dict_file = os.path.join(data_path, dataset, "d_icd_procedures.csv")
    admissions_file = os.path.join(data_path, dataset, "admissions.csv")
    patients_file = os.path.join(data_path, dataset, "patients.csv")
    note_file = os.path.join(data_path, dataset, "discharge.csv")
ddi_file = os.path.join(data_path, 'ddi_data_all.csv')
ndc2db_file = os.path.join(data_path, 'ndc2db_all.csv')
drugbankinfo_file = os.path.join(data_path, 'drugbank_drugs_info.csv')
drugbank2name_file = os.path.join(data_path, 'drugbank2name.csv')
os.makedirs(output_dir, exist_ok=True)
ddi_adverse_file = os.path.join(output_dir, 'ddi_A_final.pkl')
ehr_adjacency_file = os.path.join(output_dir, 'ehr_adj_final.pkl')
ehr_sequence_file = os.path.join(output_dir, 'records_final.pkl')
vocabulary_file = os.path.join(output_dir, 'voc_final.pkl')
med_name2idx_file = os.path.join(output_dir, 'med_name2idx.json')
ddi_mask_H_file = os.path.join(output_dir, 'ddi_mask_H.pkl')
db2SMILES_file = os.path.join(output_dir, 'db2SMILES.pkl')
data4LLM_file = os.path.join(output_dir, 'data4LLM.csv')
substructure_smiles_file = os.path.join(output_dir, "substructure_smiles.pkl")
data_file = os.path.join(output_dir, 'data.csv')
med_pd = med_process(med_file)
med_pd = codeMapping2db(med_pd)                     
db2SMILES = db2SMILES_process(drugbankinfo_file)
med_pd = med_pd[med_pd.drugbank_id.isin(db2SMILES.keys())]
med_pd.sort_values(by=['subject_id','hadm_id'], inplace=True)      
diag_pd = diag_process(diag_file)                   
pro_pd = procedure_process(procedure_file)                      
notes_pd = notes_process(note_file)
data = combine_process(med_pd, diag_pd, pro_pd, notes_pd) 
data.to_csv(data_file, index=None)
statistics(data)
diag_voc, med_voc, pro_voc = create_str_token_mapping(data)
db2SMILES = db2SMILES_process(drugbankinfo_file, med_voc)
dill.dump(db2SMILES, open(db2SMILES_file,'wb'))
records, visit_weights = create_patient_record(data, diag_voc, med_voc, pro_voc)
data4LLM = process_data4LLM(data, diag_dict_file, procedure_dict_file, drugbank2name_file, vocabulary_file, notes_pd)
data4LLM.to_csv(data4LLM_file, index=None)
ddi_adj, _ = get_ddi_matrix(records, med_voc, ddi_file)
cal_ddi_rate_score(records, ddi_adj)
ddi_mask_H, fracSet = get_ddi_mask(db2SMILES, med_voc)
dill.dump(ddi_mask_H, open(ddi_mask_H_file, "wb"))
dill.dump(fracSet, open(substructure_smiles_file, 'wb'))