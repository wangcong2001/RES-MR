import pandas as pd
from neo4j import GraphDatabase
import re

base_dir = ""
df = pd.read_csv(f"{base_dir}/data/KG/kg.csv")

URI = "bolt://localhost:7687"
AUTH = ("USERNAME", "PASSWD")

driver = GraphDatabase.driver(URI, auth=AUTH)

with driver.session() as session:
    node_count = session.run("MATCH (n) RETURN count(n) AS count").single()["count"]
    rel_count = session.run("MATCH ()-[r]->() RETURN count(r) AS count").single()["count"]

def clear_database(driver):
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

confirm = 'yes'
if confirm == 'yes':
    clear_database(driver)
else:
    driver.close()
    exit()

def import_batch(tx, rows):
    query = """
    UNWIND $rows AS row
    MERGE (a:Entity {id: toString(row.x_id)})
    ON CREATE SET 
        a.name = row.x_name,
        a.type = row.x_type,          
        a.sanitized_type = row.x_sanitized_type,  
        a.source = row.x_source
    
    MERGE (b:Entity {id: toString(row.y_id)})
    ON CREATE SET 
        b.name = row.y_name,
        b.type = row.y_type,
        b.sanitized_type = row.y_sanitized_type,
        b.source = row.y_source

    MERGE (a)-[r:INTERACTS_WITH]->(b)
    ON CREATE SET 
        r.original_type = row.relation,       
        r.sanitized_type = row.rel_sanitized_type, 
        r.display = row.display_relation
    """
    tx.run(query, rows=rows)

def sanitize_type(type_str):
    if not type_str or pd.isna(type_str):
        return "Unknown"
    
    type_mapping = {
        "gene/protein": "GeneProtein",
        "drug/chemical": "DrugChemical",
        "disease/disorder": "DiseaseDisorder"
    }
    
    if type_str in type_mapping:
        return type_mapping[type_str]
    
    cleaned = re.sub(r'[^a-zA-Z0-9]', '_', str(type_str))
    cleaned = cleaned.strip('_')
    
    if not cleaned:
        return "Unknown"
    
    parts = cleaned.split('_')
    cleaned = '_'.join([part.capitalize() for part in parts])
    
    return cleaned

df['x_sanitized_type'] = df['x_type'].apply(sanitize_type)
df['y_sanitized_type'] = df['y_type'].apply(sanitize_type)
df['rel_sanitized_type'] = df['relation'].apply(lambda x: sanitize_type(x).upper() if pd.notna(x) else "INTERACTS")

BATCH_SIZE = 1000  

with driver.session() as session:
    records = df.to_dict('records')
    
    for i in range(0, len(records), BATCH_SIZE):
        batch = records[i:i + BATCH_SIZE]
        session.execute_write(import_batch, batch)


with driver.session() as session:
    node_count = session.run("MATCH (n:Entity) RETURN count(n) as count").single()["count"]
    rel_count = session.run("MATCH ()-[r:INTERACTS_WITH]->() RETURN count(r) as count").single()["count"]
    type_counts = session.run("""
        MATCH (n:Entity)
        RETURN n.sanitized_type as type, count(*) as count
        ORDER BY count DESC
        LIMIT 10
    """).data()
    
    for row in type_counts:
        print(f"   - {row['type']}: {row['count']}")

driver.close()
