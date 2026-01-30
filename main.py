"""
LangGraph Multi-Agent Research & Summarization System
Version: 2025 Edition (with conversational memory)
"""

from typing import TypedDict, Literal, Optional, List, Dict, Annotated
from dataclasses import dataclass
from pathlib import Path
import os, json, requests, subprocess, tempfile
from dotenv import load_dotenv

# LangGraph (latest syntax)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages  # ✅ memory reducer

# LLM + RAG support
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ===============================
# 1. State Definition with Memory
# ===============================
class GraphState(TypedDict):
    # ✅ LangGraph built-in memory reducer
    messages: Annotated[list, add_messages]
    query: str
    route: Optional[Literal["web", "rag", "llm"]]
    web_results: Optional[List[Dict]]
    rag_results: Optional[List[Dict]]
    llm_answer: Optional[str]
    final_answer: Optional[str]

# ===============================
# 2. Router Helpers
# ===============================
def is_time_sensitive(query: str) -> bool:
    q = query.lower()
    time_terms = ["latest", "current", "today", "news", "update", "recent"]
    return any(t in q for t in time_terms)

def contains_dataset_keyword(query: str) -> bool:
    dataset_terms = ["company", "balance", "crsp", "compustat", "sales", "market", "r&d"]
    return any(t in query.lower() for t in dataset_terms)

# ===============================
# 3. Node Implementations
# ===============================
def gemini_generate(prompt: str, model: str = "gemini-2.5-flash-lite") -> str:
    try:
        if not GEMINI_API_KEY:
            return "No GEMINI_API_KEY found."
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        resp = requests.post(url, json=payload, timeout=30)
        data = resp.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or [{}]
        text = parts[0].get("text") or ""
        return text.strip() or "(empty response)"
    except Exception as e:
        return f"Gemini error: {e}"

def tavily_search(q: str, max_results: int = 3):
    results = []
    try:
        if not TAVILY_API_KEY:
            return [{"warning": "No TAVILY_API_KEY found. Returning stub result."}]
        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": TAVILY_API_KEY,
                "query": q,
                "search_depth": "basic",
                "include_answer": False,
                "max_results": max_results,
            },
            timeout=30,
        )
        data = resp.json()
        for r in (data.get("results") or [])[:max_results]:
            results.append({"title": r.get("title"), "snippet": r.get("content"), "url": r.get("url")})
        if not results:
            results.append({"info": "No results returned from Tavily."})
    except Exception as e:
        results.append({"error": str(e)})
    return results
def router_node(state: GraphState) -> GraphState:
    q = state["query"]
    if is_time_sensitive(q):
        state["route"] = "web"
        route_reason = "Query contains time-sensitive keywords (latest/current/today/news/update/recent)"
    elif contains_dataset_keyword(q):
        state["route"] = "rag"
        route_reason = "Query contains dataset-related keywords (company/balance/sales/market/r&d)"
    else:
        state["route"] = "llm"
        route_reason = "General reasoning query without specific routing keywords"
    
    state["messages"].append({
        "role": "system", 
        "content": f"[Router] Selected route: {state['route'].upper()} - {route_reason}"
    })
    return state

def web_research_node(state: GraphState) -> GraphState:
    q = state["query"]
    state["messages"].append({"role": "system", "content": "[Web Research Agent] Searching the web for latest information..."})
    results = tavily_search(q, max_results=3)
    state["web_results"] = results
    state["messages"].append({"role": "system", "content": f"[Web Research Agent] Found {len(results)} results:\n{json.dumps(results, indent=2)}"})
    return state

@dataclass
class RAGStore:
    vectordb: Optional[FAISS] = None

    def ensure_index(self):
        if self.vectordb:
            return
        base = Path("rag_docs")
        base.mkdir(exist_ok=True)
        sample = base / "sample.txt"
        if not sample.exists():
            sample.write_text("ACME Corp reported R&D spending growth in 2020. Market value is log-transformed.")
        docs = TextLoader(str(sample)).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        split_docs = splitter.split_documents(docs)
        embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vectordb = FAISS.from_documents(split_docs, embedder)

    def query(self, text: str, k: int = 3):
        self.ensure_index()
        res = self.vectordb.similarity_search_with_score(text, k=k)
        return [{"content": d.page_content, "score": s} for d, s in res]

RAG = RAGStore()

def rag_node(state: GraphState) -> GraphState:
    q = state["query"]
    state["messages"].append({"role": "system", "content": "[RAG Agent] Searching knowledge base..."})
    hits = RAG.query(q)
    state["rag_results"] = hits
    state["messages"].append({"role": "system", "content": f"[RAG Agent] Retrieved {len(hits)} relevant chunks:\n{json.dumps(hits, indent=2)}"})
    return state

def llm_reasoning_node(state: GraphState) -> GraphState:
    q = state["query"]
    state["messages"].append({"role": "system", "content": "[LLM Reasoning Agent] Processing query with Gemini..."})
    recent_msgs = state.get("messages", [])[-5:]
    context_list = []
    for msg in recent_msgs:
        if hasattr(msg, "content"):
            context_list.append({"role": getattr(msg, "type", "unknown"), "content": msg.content})
        elif isinstance(msg, dict):
            context_list.append(msg)
    context = json.dumps(context_list, indent=2)
    prompt = PromptTemplate.from_template(
        "Conversation memory:\n{context}\n\nYou are an expert assistant. Answer clearly based on the above when helpful.\nQuestion: {query}"
    )
    ans = gemini_generate(prompt.format(query=q, context=context))
    state["llm_answer"] = ans
    state["messages"].append({"role": "system", "content": f"[LLM Reasoning Agent] Response: {ans}"})
    return state

def summarization_node(state: GraphState) -> GraphState:
    state["messages"].append({"role": "system", "content": "[Summarization Agent] Synthesizing final response..."})
    recent_msgs = state.get("messages", [])[-10:]
    context_list = []
    for msg in recent_msgs:
        if hasattr(msg, "content"):
            context_list.append({"role": getattr(msg, "type", "unknown"), "content": msg.content})
        elif isinstance(msg, dict):
            context_list.append(msg)
    context = json.dumps(context_list, indent=2)
    
    prompt = PromptTemplate.from_template(
        "User query: {query}\nConversation memory and agent findings:\n{context}\n\nSynthesize a clear, comprehensive response based on all the information gathered by the agents."
    )
    summary = gemini_generate(prompt.format(query=state["query"], context=context))
    state["final_answer"] = summary
    state["messages"].append({"role": "assistant", "content": summary})
    return state

# ===============================
# 4. Graph Construction
# ===============================
def build_graph():
    g = StateGraph(GraphState)
    g.add_node("router", router_node)
    g.add_node("web", web_research_node)
    g.add_node("rag", rag_node)
    g.add_node("llm", llm_reasoning_node)
    g.add_node("summarizer", summarization_node)

    g.add_edge(START, "router")

    def route_selector(state: GraphState):
        return state.get("route", "llm")

    g.add_conditional_edges(
        "router",
        route_selector,
        {"web": "web", "rag": "rag", "llm": "llm"}
    )

    g.add_edge("web", "summarizer")
    g.add_edge("rag", "summarizer")
    g.add_edge("llm", "summarizer")
    g.add_edge("summarizer", END)
    return g.compile()

def graph_structure_text():
    return (
        "START -> router\n"
        "router -(web)-> web\n"
        "router -(rag)-> rag\n"
        "router -(llm)-> llm\n"
        "web -> summarizer\n"
        "rag -> summarizer\n"
        "llm -> summarizer\n"
        "summarizer -> END"
    )

def graph_structure_mermaid():
    return (
        "```mermaid\n"
        "flowchart LR\n"
        "  START --> router\n"
        "  router -->|web| web\n"
        "  router -->|rag| rag\n"
        "  router -->|llm| llm\n"
        "  web --> summarizer\n"
        "  rag --> summarizer\n"
        "  llm --> summarizer\n"
        "  summarizer --> END\n"
        "```"
    )

def render_mermaid_diagram():
    """Render Mermaid diagram to PNG using mmdc CLI if available."""
    mermaid_code = (
        "flowchart LR\n"
        "  START --> router\n"
        "  router -->|web| web\n"
        "  router -->|rag| rag\n"
        "  router -->|llm| llm\n"
        "  web --> summarizer\n"
        "  rag --> summarizer\n"
        "  llm --> summarizer\n"
        "  summarizer --> END"
    )
    
    output_path = Path("graph_structure.png")
    
    try:
        # Check if mmdc (mermaid-cli) is available
        result = subprocess.run(["mmdc", "--version"], capture_output=True, timeout=5)
        if result.returncode != 0:
            print("[Info] mermaid-cli (mmdc) not found. Skipping diagram render.")
            print("       Install with: npm install -g @mermaid-js/mermaid-cli")
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("[Info] mermaid-cli (mmdc) not found. Skipping diagram render.")
        print("       Install with: npm install -g @mermaid-js/mermaid-cli")
        return None
    
    try:
        # Write mermaid code to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.mmd', delete=False) as f:
            f.write(mermaid_code)
            temp_mmd = f.name
        
        # Render to PNG
        subprocess.run(
            ["mmdc", "-i", temp_mmd, "-o", str(output_path), "-b", "transparent"],
            check=True,
            capture_output=True,
            timeout=30
        )
        
        # Clean up temp file
        Path(temp_mmd).unlink(missing_ok=True)
        
        if output_path.exists():
            print(f"[Success] Graph diagram saved to: {output_path.absolute()}\n")
            return output_path
        else:
            print("[Warning] Diagram render completed but file not found.\n")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"[Error] Failed to render diagram: {e.stderr.decode() if e.stderr else str(e)}\n")
        return None
    except Exception as e:
        print(f"[Error] Unexpected error rendering diagram: {e}\n")
        return None

# ===============================
# 5. Runner (with Memory)
# ===============================
def run_conversation():
    graph = build_graph()
    state = {"messages": []}
    print("Graph Structure:\n" + graph_structure_text() + "\n")
    print("Mermaid Diagram:\n" + graph_structure_mermaid() + "\n")
    
    # Render visual diagram
    render_mermaid_diagram()
    
    print("Multi-Agent System Ready (type 'exit' to quit)\n")
    while True:
        try:
            q = input("You: ")
        except EOFError:
            print("\nExiting.")
            break
        if q.lower() in ["exit", "quit"]:
            break
        state["query"] = q
        state.setdefault("messages", []).append({"role": "user", "content": q})
        result = graph.invoke(state)
        print("Agent:", result["final_answer"])
        state["messages"] = result["messages"]

if __name__ == "__main__":
    run_conversation()
