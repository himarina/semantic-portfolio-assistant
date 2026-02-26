import os
from dotenv import load_dotenv

# Essential LangChain imports for RAG (Retrieval Augmented Generation)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --- CONFIGURATION & COST OPTIMIZATION ---
persist_directory = "./chroma_db"  # Local storage for the vector database
# Using 'text-embedding-3-small' for the best price-performance ratio
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 1. Database Management: Load existing or create new
if os.path.exists(persist_directory):
    print("Loading existing database from disk (Zero-cost retrieval)...")
    vectorstore = Chroma(
        persist_directory=persist_directory, 
        embedding_function=embeddings
    )
else:
    print("Creating new database (Initial embedding costs apply)...")
    # Document Loading
    documents = []
    # Iterating through 'projects/' folder to process files individually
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
            print(f"Error loading {file}: {e}")
    
    # Text Splitting
    # Larger chunk sizes to keep project descriptions cohesive
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, 
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)
    
    # Create and persist the vectorstore
    vectorstore = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings, 
        persist_directory=persist_directory
    )

# Retrieve top 11 relevant context snippets
retriever = vectorstore.as_retriever(search_kwargs={"k": 11})

# 2. Model Selection: Using gpt-4o-mini for speed and cost-efficiency
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 3. Prompt Engineering: Concise template to minimize input token costs
template = """You are a helpful portfolio assistant.
Answer questions precisely based on the provided context.
If asked for a list, use bullet points.

Context:
{context}

Question: {question}
Answer:"""
prompt = ChatPromptTemplate.from_template(template)

# 4. The Chain (using LangChain Expression Language - LCEL)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n--- Portfolio Assistant Ready! ---")

while True:
    query = input("\nYour question (or 'exit'): ")
    if query.lower() == "exit":
        break
    
    try:
        response = rag_chain.invoke(query)
        print("\nAnswer:\n", response)
    except Exception as e:
        print(f"\nError: {e}")