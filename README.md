# Astra AI Operating System 🌌

Astra AI OS is a next-generation, neural-based operating system designed to bridge the gap between complex AI model architectures and intuitive user experiences. It is a comprehensive, self-contained application that integrates a custom PyTorch Transformer model, a multi-agent orchestration system, and a workspace-scoped Retrieval-Augmented Generation (RAG) pipeline into a seamless, "Floating Obsidian" web interface.

---

## 🎯 Vision

The goal of Astra AI OS is to abstract the complexities of file systems, command lines, and manual data aggregation behind a single, intelligent text input. It acts as a specialized assistant that "lives" within your project workspaces, analyzing your documents, reasoning about your queries, and delivering high-fidelity, grounded insights without relying on external APIs.

---

## ✨ Core Features

### 1. The "Floating Obsidian" Interface
*   **Dynamic Transitions:** The chat input seamlessly glides from a centered "focus mode" (for new chats) to a docked bottom position as the conversation flows.
*   **Minimalist Chat:** A hyper-clean UI that strips away unnecessary avatars and metadata, keeping the focus entirely on the content.
*   **Glassmorphism & Micro-interactions:** Premium styling with translucent panels, subtle inner-glow buttons, and responsive hover elevations.
*   **Grounding Insights Toggle:** Users can inspect the exact context chunks retrieved from their workspace that informed the AI's response, ensuring complete transparency.

### 2. Custom Neural Engine (PyTorch)
*   **Decoder-Only Architecture:** A GPT-style transformer built from scratch using PyTorch.
*   **Custom BPE Tokenizer:** A fully functional Byte-Pair Encoding tokenizer for efficient text representation.
*   **Local Inference & Embeddings:** The system uses the local transformer's token embedding layers to generate high-dimensional vectors for semantic search.

### 3. Multi-Agent Orchestration
The backend utilizes an `AgentOrchestrator` to coordinate specialized sub-agents:
*   **Planner Agent:** Breaks down complex user queries into logical, executable steps.
*   **Research Agent:** Queries the vector database to retrieve the most relevant facts.
*   **Critic Agent:** (Architectural) Designed to audit responses for hallucination and grounding.
*   **Memory Agent:** Manages short-term conversational context and long-term semantic links.

### 4. Workspace-Scoped RAG (Retrieval-Augmented Generation)
*   **Semantic Vector Index:** Documents are chunked and converted into vectors.
*   **High-Fidelity Grounding:** When queried, the system performs a cosine-similarity search against the local index. It strictly filters out irrelevant data (using a `0.75` similarity threshold) to prevent hallucinations.
*   **Logic Synthesis:** The orchestrator synthesizes retrieved facts into a coherent "Neural Insight" report, avoiding the pitfalls of tiny-model text generation.

### 5. Intent-Aware Semantic Router
*   The system intelligently distinguishes between:
    *   **Greetings & Status:** ("Hello", "How are you?") - Responds with engaging, system-aware status updates.
    *   **Capabilities:** Explains its own features clearly.
    *   **RAG Queries:** Dives into workspace data for technical answers.
    *   **External Knowledge:** Gracefully declines hallucinating about external topics (e.g., "Mona Lisa") and suggests uploading a document for analysis.

---

## 🏗️ System Architecture

### Backend (`/backend`)
*   **`app.py`:** The main FastAPI application. Handles routing, WebSocket/SSE streaming, state management, and API endpoints.
*   **`/agents`:** Contains the Multi-Agent framework (`orchestrator.py`, `planner.py`, `researcher.py`, etc.).
*   **`/transformer`:** The raw PyTorch implementation of the attention mechanisms and GPT layers.
*   **`/tokenizer`:** Custom BPE logic and vocabulary building.
*   **`/rag`:** Document chunking, vector embedding generation, and the in-memory `VectorRetriever`.
*   **`/training`:** Modules for mock-training the demo model and handling data loaders.

### Frontend (`/backend/static`)
*   **`index.html`:** The Single Page Application (SPA) structure.
*   **`css/style.css`:** Comprehensive styling, featuring the dark/obsidian theme and CSS animations.
*   **`js/app.js`:** Vanilla JavaScript handling DOM manipulation, SSE stream parsing, dynamic UI transitions, and API calls.

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.8+
*   Node.js (for any optional frontend tooling, though the current SPA is vanilla HTML/JS/CSS)

### Installation

1.  **Navigate to the backend directory:**
    ```bash
    cd backend
    ```

2.  **Create a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    ```

3.  **Activate the Virtual Environment:**
    *   Windows: `venv\Scripts\activate`
    *   Mac/Linux: `source venv/bin/activate`

4.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: Ensure `numpy`, `torch`, and `fastapi` are installed. If missing, `pip install numpy torch fastapi uvicorn pydantic python-multipart`)*

### Running the OS

1.  **Start the FastAPI Server:**
    ```bash
    python app.py
    ```
    *The system will automatically initialize the vector indexes and train a tiny mock-model on startup if checkpoints are missing.*

2.  **Access the Interface:**
    Open your web browser and navigate to:
    **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 🛠️ Usage Examples

1.  **General Chat:** Type *"Hello"* or *"How are you?"* to see the semantic router engage in natural conversation.
2.  **Capability Check:** Type *"What can you do?"* to get a breakdown of Astra's features.
3.  **Workspace Query (RAG):** Type *"Explain Transformer attention mechanics"* or *"How does the neural search work?"* The system will retrieve facts from its pre-loaded workspace knowledge and generate a grounded "Neural Insight".
4.  **Boundary Test:** Type *"Tell me about the Mona Lisa"*. The system will accurately recognize this is outside its local workspace and suggest uploading a document.
5.  **Dynamic UI:** Start a new chat to see the input box center itself, then type a message and watch it smoothly dock to the bottom.

---

## 🔮 Future Roadmap

*   **Persistent Vector Database:** Transition from an in-memory index to a robust local database (like Chroma or FAISS).
*   **Larger Local Models:** Integrate with lightweight LLMs (e.g., Llama.cpp, Mistral) for more complex generative reasoning.
*   **Live File Ingestion:** Enable the frontend file upload button to parse, chunk, and index real PDFs and code files instantly.
*   **Autonomous Agent Actions:** Allow the agents to modify workspace files based on user prompts.

---
*Astra AI OS — Designed for deep thought, built for human intuition.*