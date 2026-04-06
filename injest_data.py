import pandas as pd
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import DataFrameLoader


CSV_FILE = "cleaned_bangalore_data.csv"

if not os.path.exists(CSV_FILE):
    print(f"Error: {CSV_FILE} not found.")
else:
    print(f"--- Loading {CSV_FILE} ---")
    
    # Force pandas to ignore the wrapping quotes and split by comma
    df = pd.read_csv(CSV_FILE, quotechar='"', skipinitialspace=True)
    
    # CRITICAL FIX: Clean the column names of any invisible characters/quotes
    df.columns = [c.strip().replace('"', '') for c in df.columns]
    
    # This prints exactly what pandas sees so we can verify it
    print("Detected columns in your CSV:", df.columns.tolist())

    # 2. SEMANTIC FEATURE ENGINEERING
    def create_summary(row):
        # We use .get() to avoid crashing if a column is missing
        name = row.get('name', 'N/A')
        loc = row.get('location', 'N/A')
        cuis = row.get('cuisines', 'N/A')
        rate = row.get('rate', 'N/A')
        
        return (
            f"Restaurant Name: {name}. "
            f"Location: {loc}. "
            f"Cuisine: {cuis}. "
            f"Rating: {rate}."
        )

    print("--- Generating Semantic Summaries ---")
    df['text_for_ai'] = df.apply(create_summary, axis=1)

    # 3. PREPARE DOCUMENTS FOR LANGCHAIN
    loader = DataFrameLoader(df, page_content_column="text_for_ai")
    docs = loader.load()

    # 4. INITIALIZE EMBEDDING MODEL (LOCAL)
    # Using a lightweight HuggingFace model that runs on your CPU/GPU
    print("--- Initializing HuggingFace Embeddings (this may take a moment) ---")
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 5. CREATE AND PERSIST VECTOR DATABASE
    # This saves the 'zomato_local_db' folder to your hard drive
    DB_DIR = "./zomato_local_db"
    
    print(f"--- Creating Vector Store in {DB_DIR} ---")
    vector_db = Chroma.from_documents(
        documents=docs,
        embedding=embedding_model,
        persist_directory=DB_DIR
    )

    print("--- SUCCESS! Data is now indexed and saved locally. ---")
    print(f"Total restaurants indexed: {len(docs)}")