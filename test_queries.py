"""
Test script for Multi-Agent Research and Summarization System
Demonstrates different routing scenarios with example queries
"""

from main import build_graph

def test_queries():
    """Run a series of test queries to demonstrate the system."""
    
    graph = build_graph()
    
    test_cases = [
        {
            "name": "Web Research Query",
            "query": "What are the latest developments in AI?",
            "expected_route": "web",
            "description": "Should route to Web Research Agent due to 'latest' keyword"
        },
        {
            "name": "RAG Query",
            "query": "What is the company's R&D spending growth?",
            "expected_route": "rag",
            "description": "Should route to RAG Agent due to 'company' and 'r&d' keywords"
        },
        {
            "name": "LLM Reasoning Query",
            "query": "Explain the concept of multi-agent systems",
            "expected_route": "llm",
            "description": "Should route to LLM Reasoning Agent (no special keywords)"
        },
        {
            "name": "Time-Sensitive Query",
            "query": "Current trends in machine learning",
            "expected_route": "web",
            "description": "Should route to Web Research Agent due to 'current' keyword"
        },
        {
            "name": "Dataset Query",
            "query": "Analyze market value trends",
            "expected_route": "rag",
            "description": "Should route to RAG Agent due to 'market' keyword"
        }
    ]
    
    print("=" * 80)
    print("MULTI-AGENT SYSTEM TEST SUITE")
    print("=" * 80)
    print()
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'=' * 80}")
        print(f"TEST CASE {i}: {test['name']}")
        print(f"{'=' * 80}")
        print(f"Query: {test['query']}")
        print(f"Expected Route: {test['expected_route'].upper()}")
        print(f"Description: {test['description']}")
        print(f"{'-' * 80}")
        
        state = {
            "messages": [],
            "query": test['query']
        }
        
        try:
            result = graph.invoke(state)
            
            # Extract route from messages
            actual_route = result.get("route", "unknown")
            
            print(f"\nActual Route: {actual_route.upper()}")
            print(f"Route Match: {'✓ PASS' if actual_route == test['expected_route'] else '✗ FAIL'}")
            
            print(f"\nFinal Answer:")
            print(f"{'-' * 80}")
            print(result.get("final_answer", "No answer generated"))
            print(f"{'-' * 80}")
            
            # Show agent activity
            print(f"\nAgent Activity Log:")
            for msg in result.get("messages", []):
                content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
                if content.startswith("["):
                    print(f"  {content.split(']')[0]}]")
            
        except Exception as e:
            print(f"\n✗ ERROR: {e}")
        
        print()
    
    print("=" * 80)
    print("TEST SUITE COMPLETED")
    print("=" * 80)

def test_memory():
    """Test conversation memory across multiple turns."""
    
    print("\n" + "=" * 80)
    print("CONVERSATION MEMORY TEST")
    print("=" * 80)
    
    graph = build_graph()
    state = {"messages": []}
    
    turns = [
        "My name is Alice and I work in AI research",
        "What did I say my name is?",
        "What field do I work in?"
    ]
    
    for i, query in enumerate(turns, 1):
        print(f"\nTurn {i}:")
        print(f"User: {query}")
        
        state["query"] = query
        state.setdefault("messages", []).append({"role": "user", "content": query})
        
        result = graph.invoke(state)
        answer = result.get("final_answer", "No answer")
        
        print(f"Agent: {answer}")
        
        state["messages"] = result["messages"]
    
    print("\n" + "=" * 80)
    print("MEMORY TEST COMPLETED")
    print("=" * 80)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--memory":
        test_memory()
    else:
        test_queries()
        
        print("\n\nTo test conversation memory, run:")
        print("  python test_queries.py --memory")
