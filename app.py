import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. LOAD THE VECTOR DATABASE
print("--- Loading local embeddings and database ---")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
DB_DIR = "./zomato_local_db"

vector_db = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embedding_model
)

# 2. INITIALIZE LOCAL LLM (Ollama)
print("--- Connecting to Llama 3 via Ollama ---")
llm = Ollama(model="llama3")

# 3. DEFINE THE SYSTEM PROMPT (Modern Style)
system_prompt = (
    "You are a Bangalore Food Expert. Use the following pieces of context "
    "about restaurants to answer the user's question. "
    "If you don't know the answer based on the context, just say you don't know. "
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# 4. CREATE THE MODERN RAG CHAIN
# This replaces the old RetrievalQA
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(vector_db.as_retriever(
    search_kwargs={"k": 3}), question_answer_chain)

# 5. THE CHAT LOOP
print("\n--- Bangalore Zomato Chatbot is Ready! ---")
print("Type 'exit' or 'quit' to stop.\n")

while True:
    user_query = input("You: ")

    if user_query.lower() in ['exit', 'quit']:
        break

    print("\nSearching and generating response...")
    # Note: Modern chains use 'input' and 'answer' keys
    response = rag_chain.invoke({"input": user_query})

    print(f"\nBot: {response['answer']}\n")
    print("-" * 30)
