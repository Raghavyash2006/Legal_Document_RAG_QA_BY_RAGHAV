# Legal Document RAG QA

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG)
system for question answering over legal documents.

## RAG Pipeline

Legal PDF Documents
↓
PDF Text Extraction
↓
Text Chunking
↓
Sentence Transformer
↓
Embeddings
↓
FAISS Vector Database
↓
User Question
↓
Question Embedding
↓
Semantic Similarity Search
↓
Relevant Legal Context
↓
Gemini LLM
↓
Source-Backed Answer

## Technologies Used

- Python
- PyMuPDF
- Sentence Transformers
- FAISS
- Gemini API
- NumPy

## Features

- Legal PDF processing
- Semantic document retrieval
- Vector-based similarity search
- RAG-based question answering
- Source document references
- Page number references
- Reduced hallucination through grounded generation