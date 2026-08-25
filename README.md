# Vectorless RAG with PageIndex and Groq

A **Vectorless Retrieval-Augmented Generation (RAG)** pipeline that uses **PageIndex** to build a hierarchical tree representation of a PDF document and **Groq-hosted LLMs** to perform structure-aware retrieval and answer generation.

Unlike conventional RAG pipelines that rely on embeddings and vector databases, this project uses the **document's hierarchical structure**—sections, subsections, titles, page numbers, and summaries—to identify relevant content.

---

## Project Overview

Traditional RAG typically follows this workflow:

```text
PDF
 ↓
Text Extraction
 ↓
Chunking
 ↓
Embeddings
 ↓
Vector Database
 ↓
Similarity Search
 ↓
Relevant Chunks
 ↓
LLM
 ↓
Answer
```

This project implements a vectorless approach:

```text
PDF
 ↓
PageIndex
 ↓
Hierarchical Document Tree
 ↓
Groq LLM Tree Search
 ↓
Relevant Node IDs
 ↓
Node Retrieval
 ↓
Groq LLM
 ↓
Grounded Answer
```

The key idea is that the LLM does not search through a collection of embedding vectors. Instead, it reasons over the **structure of the document** to identify which sections are most likely to contain the answer.

---

## Key Technologies

* **Python**
* **PageIndex** — hierarchical document indexing and tree-based retrieval
* **Groq** — LLM inference
* **GPT-OSS 120B** — tree-search reasoning
* **GPT-OSS 20B** — answer generation
* **python-dotenv** — environment variable management
* **Jupyter Notebook** — experimentation and development

---

The PDF used in this project is the paper **"Attention Is All You Need"**, which provides a structured technical document suitable for testing hierarchical retrieval.

---


---

# Pipeline

## 1. Upload the PDF

The PDF is submitted to PageIndex for processing.

## 2. Wait for Document Processing

PageIndex processes the PDF and creates its document tree.
The pipeline waits until the document has been successfully indexed.

## 3. Retrieve the PageIndex Tree

Once processing is complete, the document hierarchy is retrieved:
The resulting structure contains nodes representing sections of the document.

A simplified example:

```text
Attention Is All You Need
│
├── 1 Introduction
│
├── 2 Background
│
├── 3 Model Architecture
│   │
│   ├── 3.1 Encoder and Decoder Stacks
│   ├── 3.2 Attention
│   │   ├── 3.2.1 Scaled Dot-Product Attention
│   │   └── 3.2.2 Multi-Head Attention
│   │
│   └── 3.3 Position-wise Feed-Forward Networks
│
├── 4 Why Self-Attention
│
├── 5 Training
│
└── 6 Results
```

Each node contains information such as:

* `node_id`
* `title`
* `page_index`
* `text`
* child `nodes`

---

# 4. Visualize the Document Tree

A recursive function is used to display the hierarchy:
This allows the document structure to be inspected before retrieval.

---

# 5. Count the Document Nodes

Each node represents a potentially retrievable section.
The total number of nodes can then be calculated:

# 6. LLM-Based Tree Search

The core retrieval component is the `llm_tree_search()` function.

Instead of embedding the query and calculating vector similarity, the function sends the **document tree and user query to an LLM**.

```text
User Query
     │
     ▼
Document Tree
     │
     ▼
Groq LLM
     │
     ▼
Relevant Node IDs
```

The tree is compressed before being sent to the LLM to reduce token usage.
The LLM is instructed to return the relevant node IDs in JSON format:

# 7. Retrieve the Selected Nodes

After the LLM identifies the relevant node IDs, the corresponding nodes are located in the PageIndex tree.
 or example:

```text
Query
 ↓
"What is Self Attention?"
 ↓
LLM Tree Search
 ↓
["2.3", "3.2"]
 ↓
Retrieve corresponding sections
```

# 8. Answer Generation

The retrieved nodes are passed to a second LLM call.

The answer-generation model is:
The LLM is instructed to answer using only the retrieved context and cite the relevant section and page.
This helps reduce unsupported generation.

# 9. End-to-End Vectorless RAG

The complete pipeline is encapsulated in the final function vectorless_RAG


# Example Query

### Query

```text
What is Self Attention Mechanism?
```

### Retrieval Process

```text
"What is Self Attention Mechanism?"
              │
              ▼
       LLM Tree Search
              │
              ▼
   Relevant PageIndex Nodes
              │
              ▼
       Retrieve Sections
              │
              ▼
       Groq Answer Model
              │
              ▼
      Grounded Response
```

The answer-generation stage uses the retrieved sections rather than searching the entire document again.

---

# Why Vectorless RAG?

Traditional vector RAG has several important components:

```text
Document
 ↓
Chunking
 ↓
Embedding Model
 ↓
Vector Database
 ↓
Similarity Search
```

Vectorless RAG removes the dependency on:

* Chunk embeddings
* Vector databases
* Similarity search
* Embedding-based retrieval

Instead, it relies on the document's inherent structure.

This can be particularly useful for documents such as:

* Research papers
* Technical documentation
* Financial reports
* Legal documents
* Books
* Policy documents
* Annual reports
* Long structured PDFs

---

# Vector RAG vs Vectorless RAG

| Feature                | Vector RAG                   | Vectorless RAG                 |
| ---------------------- | ---------------------------- | ------------------------------ |
| Embeddings             | Required                     | Not required                   |
| Vector database        | Usually required             | Not required                   |
| Retrieval mechanism    | Similarity search            | Tree/structure-based reasoning |
| Document hierarchy     | Often lost during chunking   | Explicitly preserved           |
| Retrieval unit         | Chunks                       | Structured nodes/sections      |
| Long structured PDFs   | Can require careful chunking | Naturally suited to hierarchy  |
| Semantic similarity    | Core retrieval mechanism     | LLM reasoning over structure   |
| Page/section awareness | Depends on metadata          | Native to tree structure       |

---

# Architecture

```text
                  ┌─────────────────────┐
                  │        PDF          │
                  │ Attention Is All... │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │     PageIndex       │
                  │  Document Indexing  │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │   Document Tree     │
                  │ Sections/Subsections│
                  │ Pages + Summaries   │
                  └──────────┬──────────┘
                             │
                    User Query
                             │
                             ▼
                  ┌─────────────────────┐
                  │    Groq LLM         │
                  │  GPT-OSS 120B       │
                  │   Tree Search       │
                  └──────────┬──────────┘
                             │
                        Node IDs
                             │
                             ▼
                  ┌─────────────────────┐
                  │  Node Retrieval     │
                  │ Relevant Sections   │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │    Groq LLM         │
                  │   GPT-OSS 20B       │
                  │ Answer Generation   │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Grounded Answer     │
                  │ + Section Citations │
                  └─────────────────────┘
```

---

# Future Improvements

Potential improvements to this project include:

* Add multi-document retrieval
* Implement recursive tree traversal
* Add relevance scoring
* Retrieve neighboring/sibling nodes when necessary
* Add answer validation
* Add citation verification
* Implement query routing
* Compare retrieval accuracy against vector RAG
* Benchmark latency and token usage
* Add evaluation datasets
* Build a FastAPI interface
* Add a Streamlit UI
* Compare PageIndex retrieval against Chroma-based retrieval

---

# Learning Objective

This project demonstrates how RAG can be implemented **without relying on vector embeddings as the primary retrieval mechanism**. The main concept is:

> **Use the structure of the document as the retrieval index and use an LLM to reason over that structure.**

The project is intended as an exploration of **Vectorless RAG, hierarchical retrieval, and structure-aware document reasoning**.


