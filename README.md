# Semantic Portfolio Assistant 🤖💼

An intelligent RAG-based (Retrieval-Augmented Generation) interface that transforms a static project archive into a searchable, interactive knowledge base.

## 🌟 Overview
This tool allows recruiters and collaborators to "chat" with my portfolio. Beyond simple Q&A, it performs **strategic gap analyses** by matching my project history (PDFs/TXT) against specific job descriptions to identify relevant synergies and strengths for a role.

## 🛠️ Technical Toolbox
- **Orchestration:** LangChain (LCEL)
- **Model:** OpenAI GPT-4o-mini
- **Embeddings:** text-embedding-3-small
- **Vector Store:** ChromaDB (Local Persistence)
- **Data Ingestion:** PyPDF & DirectoryLoader

## 🚀 Key Features
- **Semantic Search:** Understands the deeper context of projects beyond simple keyword matching.
- **Strategic Alignment:** Automated matching of job requirements with my personal project documentation.
- **Performance Optimized:** Utilizes persistent local vector storage to minimize API latency and operational costs.
- **Data-Driven Insights:** Provides evidence-based answers pulled directly from my documented work history.

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/himarina/semantic-portfolio-assistant
   cd ai-portfolio

2. **Install dependencies:**
   (Recommended: Use a virtual environment)
   ```bash
   pip install -r requirements.txt

3. **Environment Variables:**
    ```plaintext
    OPENAI_API_KEY=your_actual_key_here

4. **Add your Data:**
    Place your project PDFs or text files into the /projects folder.

5. **Run the Assistant:**
    ```bash
    python main.py

## 📝 Author

Marina Hilken – Designer with a fascination for interaction and experience design.