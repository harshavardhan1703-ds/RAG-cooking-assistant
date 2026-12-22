import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()


def process_all_pdfs(pdf_directory):
    print(f"Scanning folder for PDFs: {pdf_directory}")
    all_documents = []
    pdf_files = list(Path(pdf_directory).glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF file(s).")

    for pdf_file in pdf_files:
        print(f"Reading: {pdf_file.name}")
        pages = PyMuPDFLoader(str(pdf_file)).load()
        print(f"Loaded {len(pages)} pages from {pdf_file.name}")
        all_documents.extend(pages)

    print(f"Total pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(raw_documents):
    print("Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(raw_documents)

    # Skip blank pages/chunks
    clean_chunks = []
    for chunk in chunks:
        if chunk.page_content.strip():
            clean_chunks.append(chunk)

    print(f"Created {len(clean_chunks)} text chunks.")
    return clean_chunks


class EmbeddingManager:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts):
        return self.model.encode(texts)


class VectorStore:
    def __init__(self, collection_name="pdf_documents", persist_directory="data/vector_store"):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        # Use cosine distance: 0 = exact match, higher = less similar
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        space = (self.collection.metadata or {}).get("hnsw:space", "l2")
        print(f"ChromaDB ready (distance metric: {space}, chunks: {self.collection.count()})")
        if space != "cosine":
            print(f"Warning: Delete '{persist_directory}' once so it rebuilds with cosine distance.")

    def add_documents(self, chunks, embeddings):
        texts = [chunk.page_content for chunk in chunks]
        emb_list = embeddings.tolist()
        existing = self.collection.count()

        # Add in small batches so large cookbooks don't hit ChromaDB's limit
        batch_size = 500
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_embs = emb_list[i : i + batch_size]
            batch_ids = [f"chunk_id_{existing + j}" for j in range(i, i + len(batch_texts))]

            self.collection.add(
                documents=batch_texts,
                embeddings=batch_embs,
                ids=batch_ids,
            )

        print(f"Added {len(texts)} chunks to ChromaDB.")


class RAGRetriever:
    def __init__(self, vector_store, embedding_manager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.last_distances = []

    def retrieve(self, query, top_k=3, max_distance=0.65):
        self.last_distances = []
        total_chunks = self.vector_store.collection.count()
        if total_chunks == 0:
            print("Vector store is empty.")
            return []

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, total_chunks),
            include=["documents", "distances"],
        )

        good_chunks = []
        if results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            distances = results["distances"][0]

            for i in range(len(docs)):
                dist = round(float(distances[i]), 4)
                self.last_distances.append(dist)

                if dist <= max_distance:
                    good_chunks.append({"content": docs[i], "distance": dist})
                else:
                    print(f"Skipped chunk {i + 1} (distance {dist} > cutoff {max_distance})")

        print(f"Distances: {self.last_distances} | Kept {len(good_chunks)} chunk(s)")
        return good_chunks


def initialize_vector_store_if_empty(vector_store, embedding_manager, pdf_directory="data/pdf_documents"):
    if vector_store.collection.count() > 0:
        print("Vector store already has data. Skipping PDF loading.")
        return

    print("Vector store is empty. Loading PDFs now...")
    raw_docs = process_all_pdfs(pdf_directory)
    if not raw_docs:
        print(f"No PDFs found in '{pdf_directory}'.")
        return

    chunks = split_documents(raw_docs)
    if not chunks:
        print("No readable text found in the PDFs.")
        return

    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vector_store.add_documents(chunks, embeddings)


def rag_simple(user_query, retriever, language_model, top_k=3, max_distance=0.65):
    retrieved_chunks = retriever.retrieve(user_query, top_k=top_k, max_distance=max_distance)

    # Stop before calling the LLM if no chunk is close enough
    if not retrieved_chunks:
        print("No chunk passed the similarity cutoff. Skipping LLM call.")
        return "Sorry, I could not find this in the provided cooking PDFs."

    context = "\n\n".join([chunk["content"] for chunk in retrieved_chunks])

    prompt = f"""You are a cooking assistant. Answer the question using ONLY the context below.

Rules:
- Do not use outside knowledge or guess missing details like calories, cooking times, or recipes.
- If the question asks about something unsafe or inedible (like motor oil or metal in a microwave), give a short safety warning and stop. Do not add a recipe.
- If the context does not have the answer, reply: "Sorry, I could not find this in the provided cooking PDFs." and mention what is missing if helpful.
- Only start with "Here's how to cook {user_query}:" if the user is asking for a recipe and that recipe is actually in the context.
- For specific factual questions (like baking time, pan size, or herbs), give a direct answer without adding a full recipe.

Context:
{context}

Question: {user_query}
Answer:"""

    print("Sending prompt to Groq LLM...")
    response = language_model.invoke(prompt)
    return response.content


if __name__ == "__main__":
    print("STARTING RAG PROJECT IN TERMINAL MODE")

    embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
    vector_store = VectorStore(
        collection_name="pdf_documents",
        persist_directory="data/vector_store",
    )
    initialize_vector_store_if_empty(
        vector_store,
        embedding_manager,
        pdf_directory="data/pdf_documents",
    )
    retriever = RAGRetriever(vector_store, embedding_manager)

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise SystemExit("Error: GROQ_API_KEY is missing in your .env file.")

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="openai/gpt-oss-20b",
        temperature=0.1,
        max_tokens=4096,
    )

    question = input("Ask any question related to your cooking PDFs: ")
    answer = rag_simple(question, retriever, llm, top_k=3, max_distance=0.65)
    print("\nFINAL ANSWER:")
    print(answer)
