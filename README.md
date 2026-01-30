# LangGraph Multi-Agent Research and Summarization System

## Overview

Multi-agent system using LangGraph that routes queries to specialized agents (Web Research, RAG, or LLM) and synthesizes comprehensive responses.

## Architecture

```mermaid
flowchart LR
  START --> router
  router -->|web| web
  router -->|rag| rag
  router -->|llm| llm
  web --> summarizer
  rag --> summarizer
  llm --> summarizer
  summarizer --> END
```

## Agents

1. **Router Agent** - Routes queries based on keywords
   - Time-sensitive ("latest", "current") → Web Research
   - Dataset ("company", "r&d", "market") → RAG
   - General → LLM Reasoning

2. **Web Research Agent** - Fetches live info via Tavily API

3. **RAG Agent** - Retrieves from FAISS vector store (local knowledge base)

4. **LLM Reasoning Agent** - Uses Gemini for general queries

5. **Summarization Agent** - Synthesizes final response

## Tech Stack

- **LangGraph** - Multi-agent orchestration
- **Gemini** - LLM (gemini-2.5-flash-lite)
- **Tavily** - Web search
- **FAISS** - Vector store
- **HuggingFace** - Embeddings (sentence-transformers/all-MiniLM-L6-v2)

## Setup

```bash
# Install dependencies
pip install langgraph langchain langchain-community "langchain-huggingface<1.0.0" faiss-cpu sentence-transformers python-dotenv requests

# Create .env file
GEMINI_API_KEY=your_key
TAVILY_API_KEY=your_key
```

## Usage

```bash
python main.py
```

## Test Examples

| Query | Route | Agent |
|-------|-------|-------|
| "Latest AI trends?" | web | Web Research |
| "Company R&D spending?" | rag | RAG |
| "Explain quantum computing" | llm | LLM Reasoning |

## Memory

- Uses LangGraph `add_messages` reducer
- Maintains conversation context (last 5-10 messages)
- Supports multi-turn dialogue

## Files

```
├── main.py              # Main application
├── test_queries.py      # Test suite
├── .env                 # API keys
├── README.md            # Documentation
└── rag_docs/            # Knowledge base
    └── sample.txt
```

## API Keys

- **Gemini**: [Google AI Studio](https://makersuite.google.com/app/apikey)
- **Tavily**: [Tavily.com](https://tavily.com/)

## Author

LangGraph Multi-Agent Assignment
