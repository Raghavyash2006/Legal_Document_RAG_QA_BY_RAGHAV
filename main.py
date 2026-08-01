# ============================================================
# RETRIEVAL-AUGMENTED GENERATION (RAG) FOR LEGAL DOCUMENT QA
# ============================================================

import os
import fitz
import faiss
import numpy as np

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai


# ============================================================
# STEP 1: LOAD GEMINI API KEY
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Please add it to your .env file."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

print("Gemini client configured successfully!")


# ============================================================
# STEP 2: LOAD PDF DOCUMENTS
# ============================================================

DOCUMENT_FOLDER = "documents"

if not os.path.exists(DOCUMENT_FOLDER):
    raise FileNotFoundError(
        f"'{DOCUMENT_FOLDER}' folder not found."
    )


pdf_files = [
    os.path.join(DOCUMENT_FOLDER, file)
    for file in os.listdir(DOCUMENT_FOLDER)
    if file.lower().endswith(".pdf")
]


if len(pdf_files) == 0:
    raise FileNotFoundError(
        "No PDF files found inside the documents folder."
    )


print("\nLegal documents found:")

for pdf_file in pdf_files:
    print("-", os.path.basename(pdf_file))


# ============================================================
# STEP 3: EXTRACT TEXT + PAGE NUMBERS FROM PDFs
# ============================================================

documents = []

print("\nExtracting text from PDFs...")


for pdf_file in pdf_files:

    pdf = fitz.open(pdf_file)

    print(f"Reading: {os.path.basename(pdf_file)}")

    for page_number, page in enumerate(pdf):

        text = page.get_text("text")

        if text.strip():

            documents.append(
                {
                    "text": text,
                    "source": os.path.basename(pdf_file),
                    "page": page_number + 1
                }
            )

    pdf.close()


print("\nPDF extraction completed!")
print("Total pages containing text:", len(documents))


# ============================================================
# STEP 4: SPLIT DOCUMENTS INTO SMALLER CHUNKS
# ============================================================

def create_chunks(documents, chunk_size=800, overlap=150):

    chunks = []

    for document in documents:

        text = document["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append(
                    {
                        "text": chunk_text,
                        "source": document["source"],
                        "page": document["page"]
                    }
                )

            start += chunk_size - overlap

    return chunks


chunks = create_chunks(documents)


print("\nText chunking completed!")
print("Total chunks created:", len(chunks))


# ============================================================
# STEP 5: LOAD SENTENCE TRANSFORMER EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# ============================================================
# STEP 6: GENERATE EMBEDDINGS FOR ALL DOCUMENT CHUNKS
# ============================================================

print("\nGenerating document embeddings...")

chunk_texts = [
    chunk["text"]
    for chunk in chunks
]


embeddings = embedding_model.encode(
    chunk_texts,
    show_progress_bar=True,
    convert_to_numpy=True
)


embeddings = embeddings.astype("float32")


print("\nEmbeddings generated successfully!")
print("Embedding shape:", embeddings.shape)


# ============================================================
# STEP 7: CREATE FAISS VECTOR DATABASE
# ============================================================

faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)


print("\nFAISS vector database created successfully!")
print("Total vectors stored:", index.ntotal)


# ============================================================
# STEP 8: RETRIEVE RELEVANT LEGAL DOCUMENT CHUNKS
# ============================================================

def retrieve_documents(question, top_k=5):

    # Convert question into an embedding
    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    # Normalize question embedding
    faiss.normalize_L2(question_embedding)

    # Search FAISS vector database
    scores, indices = index.search(
        question_embedding,
        top_k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx != -1:

            result = chunks[idx].copy()

            result["score"] = float(score)

            results.append(result)

    return results


# ============================================================
# STEP 9: RAG QUESTION-ANSWERING FUNCTION
# ============================================================

def ask_question(question, top_k=5):

    # --------------------------------------------------------
    # 1. Retrieve relevant legal document chunks
    # --------------------------------------------------------

    retrieved_docs = retrieve_documents(
        question,
        top_k=top_k
    )


    # --------------------------------------------------------
    # 2. Build context for Gemini
    # --------------------------------------------------------

    context_parts = []


    for i, doc in enumerate(
        retrieved_docs,
        1
    ):

        context_parts.append(
            f"""
SOURCE {i}

Document: {doc['source']}
Page: {doc['page']}

Content:
{doc['text']}
"""
        )


    context = "\n".join(context_parts)


    # --------------------------------------------------------
    # 3. Create grounded RAG prompt
    # --------------------------------------------------------

    prompt = f"""
You are a Legal Document Question Answering Assistant.

Your job is to answer questions ONLY using the legal
document context provided below.

STRICT RULES:

1. Use ONLY information present in the provided context.

2. Do NOT use outside knowledge.

3. Do NOT invent legal information.

4. If the provided context does not contain enough
   information to answer the question, say exactly:

   "The answer is not available in the provided legal documents."

5. Keep the answer clear and concise.

6. Mention the supporting document and page number.

7. Do not make assumptions beyond the retrieved evidence.


LEGAL DOCUMENT CONTEXT:

{context}


USER QUESTION:

{question}


Provide your answer in this format:

ANSWER:
<answer based only on the provided context>

SOURCES:
<document name and page number>
"""


    # --------------------------------------------------------
    # 4. Send retrieved context + question to Gemini
    # --------------------------------------------------------

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        answer_text = response.text

    except Exception as error:

        print("\nError while communicating with Gemini:")
        print(error)

        return None


    # --------------------------------------------------------
    # 5. Display final answer
    # --------------------------------------------------------

    print("\n" + "=" * 80)

    print("LEGAL DOCUMENT RAG SYSTEM")

    print("=" * 80)


    print("\nQUESTION:")

    print(question)


    print("\n" + answer_text)


    # --------------------------------------------------------
    # 6. Display retrieved evidence
    # --------------------------------------------------------

    print("\nRETRIEVED EVIDENCE:")


    for i, doc in enumerate(
        retrieved_docs,
        1
    ):

        print(
            f"{i}. "
            f"{doc['source']} | "
            f"Page {doc['page']} | "
            f"Similarity: {doc['score']:.3f}"
        )


    print("=" * 80)


    return answer_text


# ============================================================
# STEP 10: INTERACTIVE LEGAL DOCUMENT QA SYSTEM
# ============================================================

print("\n")
print("=" * 80)
print("RETRIEVAL-AUGMENTED GENERATION FOR LEGAL DOCUMENT QA")
print("=" * 80)

print("\nSystem is ready!")

print(
    "\nAsk questions about the legal documents "
    "stored inside the documents folder."
)

print("\nType 'exit' to stop the program.")


# Keep asking questions until user exits

while True:

    print("\n" + "-" * 80)

    question = input(
        "\nEnter your legal question: "
    ).strip()


    if question.lower() in [
        "exit",
        "quit",
        "q"
    ]:

        print(
            "\nThank you for using "
            "the Legal Document RAG System!"
        )

        break


    if not question:

        print(
            "Please enter a valid question."
        )

        continue


    ask_question(question)