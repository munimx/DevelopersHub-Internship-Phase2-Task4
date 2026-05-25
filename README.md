# Task 4 — Context Aware Chatbot Using LangChain + RAG

## Objective
Build a context-aware conversational chatbot using Retrieval Augmented Generation (RAG) with multi-turn memory, vector search, and a Streamlit UI.

## Architecture
User Query → Conversation Memory → Retriever → Vector DB → Relevant Chunks → LLM → Answer → UI

## RAG Flow
1. Load documents from `data/docs/` or uploaded files.
2. Chunk documents (size 800, overlap 100).
3. Create embeddings with a configurable model.
4. Build or reload a local FAISS index.
5. Retrieve top-k relevant chunks.
6. Inject context + history into the prompt.
7. Generate response with source attribution.

## Embeddings
Default: `sentence-transformers/all-MiniLM-L6-v2`  
Alternative: `BAAI/bge-small-en-v1.5`

## Memory
Uses conversation buffer memory with a configurable window to preserve multi-turn context and follow-up handling.

## Deployment
1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Add API keys in `.env`:
   ```
   OPENAI_API_KEY=
   GOOGLE_API_KEY=
   MISTRAL_API_KEY=
   LLM_PROVIDER=openai
   ```
3. Run the app:
   ```
   streamlit run app/streamlit_app.py
   ```

## Results
Evaluation notebook is provided under `notebooks/` with retrieval and relevance checks. You can extend it with RAGAS metrics.
