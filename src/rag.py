import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from pageindex import PageIndexClient
from groq import Groq


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

PAGEINDEX_API_KEY = os.environ.get("PAGEINDEX_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not PAGEINDEX_API_KEY:
    raise ValueError("PAGEINDEX_API_KEY is not set.")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set.")


# --------------------------------------------------
# Clients
# --------------------------------------------------

pi_client = PageIndexClient(
    api_key=PAGEINDEX_API_KEY
)

groq_client = Groq(
    api_key=GROQ_API_KEY
)


# --------------------------------------------------
# PageIndex document processing
# --------------------------------------------------

def build_pageindex_tree(pdf_path: str) -> list:
    """
    Upload a PDF to PageIndex, wait for processing,
    and return the generated document tree.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    print(f"Uploading PDF: {pdf_path}")

    result = pi_client.submit_document(
        str(pdf_path)
    )

    doc_id = result["doc_id"]

    print(f"Document submitted. Document ID: {doc_id}")

    while True:

        status_result = pi_client.get_document(
            doc_id
        )

        status = status_result.get("status")

        print(f"Document status: {status}")

        if status == "completed":
            print("Tree index is ready!")
            break

        elif status == "failed":
            raise RuntimeError(
                "PageIndex document processing failed."
            )

        time.sleep(5)

    tree_result = pi_client.get_tree(
        doc_id,
        node_summary=True
    )

    return tree_result.get("result", [])


# --------------------------------------------------
# LLM Tree Search
# --------------------------------------------------

def llm_tree_search(
    query: str,
    tree: list,
    model: str = "openai/gpt-oss-120b"
) -> dict:
    """
    Use an LLM to identify the most relevant
    nodes in the PageIndex document tree.
    """

    def compress(nodes):

        out = []

        for node in nodes:

            entry = {
                "node_id": node["node_id"],
                "title": node["title"],
                "page": node.get(
                    "page_index",
                    "?"
                ),
                "summary": node.get(
                    "text",
                    ""
                )[:150]
            }

            if node.get("nodes"):
                entry["children"] = compress(
                    node["nodes"]
                )

            out.append(entry)

        return out

    compressed_tree = compress(tree)

    prompt = f"""
You are given a query and a document's tree structure.

Your task is to identify which node IDs most likely
contain the answer to the query.

Analyze the document structure and select the
most relevant node IDs.

Query:
{query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Return ONLY valid JSON:

{{
    "thinking": "Brief explanation of why these nodes are relevant",
    "node_list": ["node_id1", "node_id2"]
}}
"""

    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object"
        }
    )

    return json.loads(
        response.choices[0]
        .message
        .content
    )


# --------------------------------------------------
# Node Retrieval
# --------------------------------------------------

def find_nodes_by_ids(
    tree: list,
    target_ids: list
) -> list:
    """
    Recursively find nodes matching the
    selected node IDs.
    """

    found = []

    for node in tree:

        if node["node_id"] in target_ids:
            found.append(node)

        if node.get("nodes"):
            found.extend(
                find_nodes_by_ids(
                    node["nodes"],
                    target_ids
                )
            )

    return found


# --------------------------------------------------
# Answer Generation
# --------------------------------------------------

def generate_answer(
    query: str,
    nodes: list,
    model: str = "openai/gpt-oss-20b"
) -> str:
    """
    Generate a grounded answer using
    retrieved document sections.
    """

    if not nodes:
        return (
            "No relevant sections found "
            "in the document."
        )

    context_parts = []

    for node in nodes:

        context_parts.append(
            f"[Section: '{node['title']}' | "
            f"Page {node.get('page_index', '?')}]\n"
            f"{node.get('text', 'Content not available.')}"
        )

    context = "\n\n---\n\n".join(
        context_parts
    )

    prompt = f"""
You are an expert document analyst.

Answer the question using ONLY the provided context.

For every claim you make, cite the section
title and page number in parentheses.

Be concise and precise.

Question:
{query}

Context:
{context}

Answer:
"""

    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# --------------------------------------------------
# Complete Vectorless RAG Pipeline
# --------------------------------------------------

def vectorless_rag(
    query: str,
    tree: list,
    verbose: bool = True
) -> str:
    """
    Complete Vectorless RAG pipeline:

    1. LLM tree search
    2. Node retrieval
    3. Grounded answer generation
    """

    if verbose:

        print("=" * 55)
        print(f"Query: {query}")
        print("=" * 55)

    # Step 1: Tree Search

    search_result = llm_tree_search(
        query,
        tree
    )

    node_ids = search_result.get(
        "node_list",
        []
    )

    if verbose:

        print(
            f"\nReasoning: "
            f"{search_result.get('thinking', '')[:200]}..."
        )

        print(
            f"Retrieved node IDs: {node_ids}"
        )

    # Step 2: Retrieve Nodes

    nodes = find_nodes_by_ids(
        tree,
        node_ids
    )

    if verbose:

        print(
            f"Sections found: "
            f"{[n['title'] for n in nodes]}"
        )

    # Step 3: Generate Answer

    answer = generate_answer(
        query,
        nodes
    )

    if verbose:

        print(f"\nAnswer:\n{answer}")

    return answer


if __name__ == "__main__":

    pdf_path = "data/AttentionIsAllYouNeed.pdf"

    tree = build_pageindex_tree(pdf_path)

    answer = vectorless_rag(
        query="What is the Self Attention mechanism?",
        tree=tree
    )

    print("\nFinal Answer:")
    print(answer)