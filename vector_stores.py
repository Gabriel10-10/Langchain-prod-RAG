from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv

load_dotenv()

embedding_model = os.getenv("EMBEDDING_MODEL")
langchain_embedding_model = OllamaEmbeddings(model = embedding_model)

# Sample documents
SAMPLE_DOCS = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models.",
        metadata={"source": "langchain_docs", "topic": "overview"},
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        metadata={"source": "langgraph_docs", "topic": "overview"},
    ),
    Document(
        page_content="Vector stores are databases optimized for storing and searching embeddings.",
        metadata={"source": "vector_guide", "topic": "database"},
    ),
    Document(
        page_content="RAG combines retrieval with generation for more accurate LLM responses.",
        metadata={"source": "rag_guide", "topic": "architecture"},
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors for semantic similarity.",
        metadata={"source": "embeddings_guide", "topic": "fundamentals"},
    ),
    Document(
        page_content="Chroma is an open-source embedding database for AI applications.",
        metadata={"source": "chroma_docs", "topic": "database"},
    ),
    Document(
        page_content="FAISS is a library for efficient similarity search developed by Facebook.",
        metadata={"source": "faiss_docs", "topic": "database"},
    ),
    Document(
        page_content="Pinecone is a managed vector database service for production workloads.",
        metadata={"source": "pinecone_docs", "topic": "database"},
    ),
]

def chroma_basics():
    vectorstore = Chroma.from_documents(
        documents=SAMPLE_DOCS,
        embedding=langchain_embedding_model,
    )
    print(f"Vector store created with {vectorstore._collection.count()} documents.")

    # perform similarity search
    query = "What is chromachain?"
    results = vectorstore.similarity_search(query, k=2)

    print(f"Top 2 results for the query '{query}': ")
    for i, doc in enumerate(results):
        print(
            f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
        )


def similarity_search_with_scores():
    vectorstore = Chroma.from_documents(
        documents=SAMPLE_DOCS,
        embedding=langchain_embedding_model
    )
    print(f"Vector store created with {vectorstore._collection.count()} documents.")

    # perform similarity search
    query = "How do embeddings and vector stores support RAG, and how do Chroma, FAISS, and Pinecone fit into that workflow?"
    results_with_scores = vectorstore.similarity_search_with_score(query, k=3)

    print(f"Top 3 results for the query '{query}': ")
    for i, (doc, score) in enumerate(results_with_scores):
        print(
            f"Result {i+1}: {doc.page_content} (Score: {score:.4f}, {doc.metadata['source']})"
        )

def metadata_filtering():
    vectorstore = Chroma.from_documents(
        documents=SAMPLE_DOCS,
        embedding=langchain_embedding_model
    )
    print(f"Vector store created with {vectorstore._collection.count()} documents.")

    # perform normal similarity search
    query = "What databases are available?"
    normal_results = vectorstore.similarity_search(query, k=5)

    print(f"Results without metadata filtering for query '{query}': ")
    for i, doc in enumerate(normal_results):
        print(
            f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
        )

    filter_criteria = {"topic": "database"}    
    filtered_results = vectorstore.similarity_search(query, k=5, filter=filter_criteria)
    
    print("------------------------------------------------------------------------------------------------------------------------------------------")
    print(f"Results with metadata filtering for query '{query}': ")
    for i, doc in enumerate(filtered_results):
        print(
            f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
        )


if __name__ == "__main__":
    metadata_filtering()