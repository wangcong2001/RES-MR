import os
import logging
import sys
from typing import List, Dict
import pandas as pd
from tqdm import tqdm
import dill
from neo4j import GraphDatabase
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
logger = logging.getLogger(__name__)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="EMBEDDING_MODEL_PATH", 
    trust_remote_code=True
)

class MedicalGraphRetriever:
    def __init__(self, uri, auth):
        self.driver = GraphDatabase.driver(uri, auth=auth)
    def close(self):
        self.driver.close()
    def query(self, cypher_query, parameters=None):
        with self.driver.session() as session:
            result = session.run(cypher_query, parameters)
            return [record.data() for record in result]

    def get_all_disease_entities(self) -> List[str]:
        cypher = """
        MATCH (n:Entity)
        WHERE n.sanitized_type IN ['Disease', 'Symptom', 'SideEffect', 'DiseaseDisorder']
        RETURN DISTINCT n.name as name
        LIMIT 50000 
        """
        results = self.query(cypher)
        names = [r['name'] for r in results if r['name']]
        logger.info(f"✅ Loaded {len(names)} entities from Graph.")
        return names
    
    def search_entity_id_fuzzy(self, name: str, entity_type: str = None) -> List[str]:
        if not name or len(name) < 2: return []
        cypher = """
        MATCH (n:Entity)
        WHERE toLower(n.name) CONTAINS toLower($name)
        """
        if entity_type:
            cypher += f" AND n.sanitized_type = '{entity_type}'"
        cypher += " RETURN n.id, n.name LIMIT 5"
        return [r['n.id'] for r in self.query(cypher, {"name": name})]
    
    def get_positive_intervention(self, diagnosis_name: str, fuzzy=True) -> List[Dict]:
        if fuzzy:
            ids = self.search_entity_id_fuzzy(diagnosis_name)
        else:
            ids = self.search_entity_id_fuzzy(diagnosis_name) 
        if not ids: return []
        cypher = """
        MATCH (d:Entity)-[r:INTERACTS_WITH]->(m:Entity)
        WHERE d.id IN $ids
          AND (toLower(r.original_type) CONTAINS 'indication' OR toLower(r.original_type) CONTAINS 'off-label')
        RETURN m.name as drug, r.original_type as reason
        LIMIT 15
        """
        return self.query(cypher, {"ids": ids})

    def get_negative_constraint(self, entity_name: str, fuzzy=True) -> List[Dict]:
        ids = self.search_entity_id_fuzzy(entity_name)
        if not ids: return []

        cypher = """
        MATCH (d:Entity)-[r:INTERACTS_WITH]-(m:Entity)
        WHERE d.id IN $ids
          AND (toLower(r.original_type) CONTAINS 'contraindication' OR toLower(r.original_type) CONTAINS 'drug_effect')
        RETURN m.name as drug, r.original_type as reason
        LIMIT 15
        """
        return self.query(cypher, {"ids": ids})

    def get_drug_interactions(self, drug_name: str) -> List[Dict]:
        ids = self.search_entity_id_fuzzy(drug_name)
        if not ids: return []

        cypher = """
        MATCH (d:Entity)-[r:INTERACTS_WITH]-(m:Entity)
        WHERE d.id IN $ids
          AND (toLower(r.original_type) CONTAINS 'interact' OR toLower(r.sanitized_type) = 'DDI')
        RETURN m.name as drug, r.original_type as reason
        LIMIT 10
        """
        return self.query(cypher, {"ids": ids})

class PatientInterventionSystem:
    def __init__(self, graph_retriever: MedicalGraphRetriever):
        self.graph = graph_retriever
        
        self._initialize_semantic_index()

    def _initialize_semantic_index(self):
        all_entities = self.graph.get_all_disease_entities()
        
        if not all_entities:
            self.retriever = None
            return

        docs = [Document(text=name, metadata={"original_name": name}) for name in all_entities]
        
        index = VectorStoreIndex.from_documents(docs)
        
        self.retriever = index.as_retriever(similarity_top_k=5)

    def _hybrid_semantic_extraction(self, clinical_notes: str, top_k: int = 5, threshold: float = 0.55) -> List[str]:
        if not self.retriever:
            return []
            
        self.retriever.similarity_top_k = top_k
        query = f"Medical conditions, symptoms, and risk factors mentioned: {clinical_notes}"
        
        nodes = self.retriever.retrieve(query)
        
        found_entities = []
        for node in nodes:
            if node.score > threshold:
                entity_name = node.metadata["original_name"]
                found_entities.append(entity_name)
                
        return found_entities

    def process_patient(self, patient_data: Dict):
        logger.info(f"Processing Patient: {patient_data['patient_id']}...")
        
        candidates_map = {} 
        risks_map = {}
        for diag in patient_data['diagnoses']:
            for res in self.graph.get_positive_intervention(diag, fuzzy=True):
                candidates_map[res['drug']] = f"Treats {diag}"
            for res in self.graph.get_negative_constraint(diag, fuzzy=True):
                risks_map[res['drug']] = f"Contraindicated for {diag}"

        for med in patient_data['prior_medications']:
            for res in self.graph.get_drug_interactions(med):
                risks_map[res['drug']] = f"Interacts with {med}"

        if len(candidates_map) > 0 and len(risks_map) > 0:
            logger.info(f"  [Structured Data] Found {len(candidates_map)} candidates and {len(risks_map)} risks from structured data.")
            threshold = 0.5
        else:
            threshold = 0.2
        implied_conditions = self._hybrid_semantic_extraction(patient_data['clinical_notes'], top_k=5, threshold=threshold)
        
        if implied_conditions:
            for condition in implied_conditions:
                for res in self.graph.get_positive_intervention(condition, fuzzy=True):
                    candidates_map[res['drug']] = f"Treats implied {condition}"
                for res in self.graph.get_negative_constraint(condition, fuzzy=True):
                    risks_map[res['drug']] = f"Contraindicated for implied {condition}"
        final_s_pos = []
        final_s_neg = []
        for drug, reason in candidates_map.items():
            entry = {"drug": drug, "reason": reason, "type": "candidate"}
            final_s_pos.append(entry)

        for drug, reason in risks_map.items():
            final_s_neg.append({"drug": drug, "reason": reason, "type": "risk"})

        return final_s_pos, final_s_neg



def safe_eval_list(x):
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    try:
        value = eval(s)
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]
    except Exception:
        return []



base_dir = "LOGGING_BASE_DIR"
input_csv   = base_dir + "data4LLM_with_note.csv"
output_path = base_dir + "retrieval_results.pkl"

log_file = os.path.join(base_dir, "log/retrieval.log")
os.makedirs(os.path.dirname(log_file), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)


URI = "bolt://localhost:7687"
AUTH = ("USERNAME", "PASSWD")

retriever = MedicalGraphRetriever(URI, AUTH)
system = PatientInterventionSystem(retriever)


df = pd.read_csv(input_csv)

df["ADMITTIME_PARSED"] = pd.to_datetime(df.get("ADMITTIME"), errors="coerce")
df = df.sort_values(["SUBJECT_ID", "ADMITTIME_PARSED", "HADM_ID"]).reset_index(drop=True)

unique_subjects = df["SUBJECT_ID"].nunique()

skip_hadm_ids = []
processed_hadm_ids = set(skip_hadm_ids)

last_admissions = df.groupby("SUBJECT_ID", sort=False).tail(1).copy()
last_admissions["HADM_ID_STR"] = last_admissions["HADM_ID"].astype(str)
pending_subjects = set(
    last_admissions.loc[
        ~last_admissions["HADM_ID_STR"].isin(skip_hadm_ids),
        "SUBJECT_ID",
    ]
)

if not pending_subjects:
    pass

df_pending = df[df["SUBJECT_ID"].isin(pending_subjects)].copy()
subject_groups = df_pending.groupby("SUBJECT_ID", sort=False)

count = 0
output = {}
try:
    for subject_id, group in tqdm(subject_groups, total=len(pending_subjects) or 1):
        group_sorted = group.sort_values(["ADMITTIME_PARSED", "HADM_ID"])
        if group_sorted.empty:
            continue
        last_row = group_sorted.iloc[-1]
        hadm_id = last_row.get("HADM_ID")
        hadm_id_str = str(hadm_id)
        if hadm_id_str in processed_hadm_ids:
            continue

        history_rows = group_sorted.iloc[:-1]
        diag_set = set()
        proc_set = set()
        drug_set = set()
        for row in history_rows.itertuples():
            diag_list = safe_eval_list(getattr(row, "diagnose", "[]"))
            proc_list = safe_eval_list(getattr(row, "procedure", "[]"))
            drug_list = safe_eval_list(getattr(row, "drug_name", "[]"))
            diag_set.update([str(d).strip() for d in diag_list if str(d).strip()])
            proc_set.update([str(p).strip() for p in proc_list if str(p).strip()])
            drug_set.update([str(m).strip() for m in drug_list if str(m).strip()])

        gender = last_row.get("GENDER", "")
        age = last_row.get("AGE", "")
        admit_time = last_row.get("ADMITTIME", "")

        hpi = last_row.get("history of present illness", "")
        pmh = last_row.get("past medical history", "")
        allergies = last_row.get("allergies", "")
        med_on_adm = last_row.get("med_on_adm", "")

        diag_list = safe_eval_list(getattr(row, "diagnose", "[]"))
        proc_list = safe_eval_list(getattr(row, "procedure", "[]"))
        drug_list = safe_eval_list(getattr(row, "drug_name", "[]"))
        diag_set.update([str(d).strip() for d in diag_list if str(d).strip()])
        proc_set.update([str(p).strip() for p in proc_list if str(p).strip()])
        drug_set.update([str(m).strip() for m in drug_list if str(m).strip()])
        clinical_notes = f'''A patient presents with the following information:
Gender: {gender},Age: {age}.
Patient History of Present Illness: {hpi};
Past Medical History: {pmh};
Allergies: {allergies};
Medications on Admission: {med_on_adm}.
'''
        row_index = int(last_row.name)
        sample_patient = {
            "patient_id": f"{subject_id}_{hadm_id}",
            "diagnoses": list(diag_set),
            "procedures": list(proc_set),
            "prior_medications": list(drug_set),
            "clinical_notes": clinical_notes,
        }

        s_pos, s_neg = system.process_patient(sample_patient)
        
        retrieval_data = {
            'SUBJECT_ID': subject_id,
            'HADM_ID': hadm_id,
            'retrieved_positive_interventions': s_pos,
            'retrieved_negative_constraints': s_neg,
        }
        output[hadm_id_str] = retrieval_data

except Exception as e:
    import traceback
    traceback.print_exc()
finally:
    with open(output_path, "wb") as f:
        dill.dump(output, f)
    retriever.close()
