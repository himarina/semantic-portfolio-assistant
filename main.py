import os
from dotenv import load_dotenv

# Wichtige Importe
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader

load_dotenv()

# --- KONFIGURATION FÜR SPARFUCHSE ---
persist_directory = "./chroma_db"  # Hier wird die Datenbank gespeichert
embeddings = OpenAIEmbeddings(model="text-embedding-3-small") # Die günstigste Embedding-Variante

# 1. Datenbank laden oder neu erstellen
if os.path.exists(persist_directory):
    print("Lade bestehende Datenbank von Festplatte (0 € Kosten)...")
    vectorstore = Chroma(
        persist_directory=persist_directory, 
        embedding_function=embeddings
    )
else:
    print("Erstelle neue Datenbank (einmalige Kosten für Embeddings)...")
    # Dokumente laden
    documents = []
    # Wir gehen jede Datei im Ordner "projects/" einzeln durch
    for file in os.listdir("projects/"):
        file_path = os.path.join("projects/", file)
        ext = os.path.splitext(file)[1].lower()
        
        try:
            if ext == ".txt":
                loader = TextLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
            elif ext == ".pdf":
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
        except Exception as e:
            print(f"Fehler beim Laden von {file}: {e}")
    
    # Text splitten
    # Größere Chunks, damit Projekte eher als Ganzes erhalten bleiben
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, # Größerer Puffer
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)
    
    # Datenbank erstellen und lokal speichern
    vectorstore = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings, 
        persist_directory=persist_directory
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 11})

# 2. Das günstigste & beste Modell für diesen Zweck
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 3. Prompt (Kurz gehalten, spart ebenfalls Input-Kosten)
template = """Du bist ein hilfreicher Portfolio-Assistent. 
Beantworte die Fragen präzise basierend auf dem Kontext. 
Falls nach einer Aufzählung gefragt wird, nutze Bulletpoints.

Kontext:
{context}

Frage: {question}
Antwort:"""
prompt = ChatPromptTemplate.from_template(template)

# 4. Die Chain (LCEL)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n--- Portfolio Assistant bereit! ---")

while True:
    query = input("\nDeine Frage (oder 'exit'): ")
    if query.lower() == "exit":
        break
    
    try:
        response = rag_chain.invoke(query)
        print("\nAntwort:\n", response)
    except Exception as e:
        print(f"\nFehler: {e}")