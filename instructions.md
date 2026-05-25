# Task 4 — Context Aware Chatbot Using LangChain + RAG

## Objective

Build a context-aware conversational chatbot using Retrieval Augmented
Generation.

Requirements:

- LangChain based architecture
- Context memory
- Vector search
- External knowledge retrieval
- Streamlit deployment
- Multi-turn conversations

---

# Dataset / Knowledge Base

Use custom documents:

Allowed:

- PDFs
- TXT
- Markdown
- Internal docs
- Wikipedia exports

Place in:

data/docs/

Support multiple files.

---

# Architecture

User Query

↓

Conversation Memory

↓

Retriever

↓

Vector Database

↓

Relevant Chunks

↓

LLM

↓

Answer Generation

↓

UI

---

# Project Structure

task4-rag-chatbot/

│── app/ │ └── streamlit_app.py │ │── data/ │ └── docs/ │ │── src/ │ ├──
ingest.py │ ├── chunking.py │ ├── embeddings.py │ ├── retriever.py │ ├──
memory.py │ ├── rag_chain.py │ ├── llm.py │ └── utils.py │ │── vector_store/ │
│── notebooks/ │ │── tests/ │ │── README.md │── requirements.txt

---

# Embeddings

Use one:

sentence-transformers/all-MiniLM-L6-v2

OR

BAAI/bge-small-en-v1.5

Chunk size:

800

Overlap:

100

Store metadata:

source page chunk_id

---

# Vector DB

Preferred:

FAISS

Optional:

ChromaDB

Persist locally.

Allow reload.

Implement:

add_documents()

search()

similarity_search()

top_k retrieval

Default:

k=5

---

# LLM Layer

Options:

OpenAI

Gemini

Mistral

Llama

Prefer configurable provider.

Create abstraction:

generate_answer()

No vendor lock.

---

# Memory

Implement:

ConversationBufferMemory

OR

summary memory

Features:

remember user questions

maintain context

follow-up handling

multi-turn support

Example:

User: Who created transformers?

Bot: Google researchers.

User: When?

Bot: Uses previous context.

---

# Retrieval Pipeline

Steps:

1. Load docs
2. Chunk docs
3. Create embeddings
4. Build FAISS index
5. Retrieve relevant chunks
6. Inject context
7. Generate response

Use RAG chain.

Must show source citations.

Example output:

Answer

Sources: doc1.pdf page 4 wiki_transformers.txt

---

# Streamlit UI

Include:

chat history

sidebar:

- upload docs
- clear memory
- rebuild index

main area:

- chat interface
- source viewer
- retrieved chunks

Add typing indicator.

---

# Evaluation

Evaluate:

Retrieval quality

Response relevance

Context retention

Latency

Optional:

RAGAS metrics

Store results.

---

# Deployment

Local:

streamlit run app/streamlit_app.py

Environment:

.env

Variables:

OPENAI_API_KEY= GOOGLE_API_KEY= MISTRAL_API_KEY=

---

# Deliverables

Provide:

ingestion pipeline

vector store

memory module

retriever

chat app

evaluation notebook

README

README:

1. Objective
2. Architecture
3. RAG Flow
4. Embeddings
5. Memory
6. Deployment
7. Results

---

# Advanced Requirements

Add:

document upload

streaming responses

source attribution

context window management

hallucination reduction

fallback retrieval

logging

---

# Success Criteria

System supports:

multi-turn chat

memory

RAG retrieval

document search

citation output

Streamlit deployment
