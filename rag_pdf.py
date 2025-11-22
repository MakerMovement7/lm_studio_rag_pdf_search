#!/usr/bin/env python3
"""
RAG PDF Query Script
Processes a PDF, creates embeddings, and queries local LLM via LM Studio
"""

import os
import json
import requests
import numpy as np
from typing import List, Dict, Any
import re
import time

# Try multiple PDF libraries
try:
    import pymupdf  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

import chromadb
from sentence_transformers import SentenceTransformer

class PDFRagSystem:
    def __init__(self,
                 pdf_path: str,
                 lm_studio_url: str = "http://localhost:1234/v1/chat/completions",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 chunk_size: int = 600,
                 chunk_overlap: int = 150):

        self.pdf_path = pdf_path
        self.lm_studio_url = lm_studio_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print("🚀 Initializing RAG System...")

        # Initialize embedding model
        print("📥 Loading embedding model...")
        self.embedder = SentenceTransformer(embedding_model)

        # Initialize ChromaDB
        print("🗄️ Setting up vector database...")
        self.chroma_client = chromadb.Client()

        # Create or get collection
        try:
            self.collection = self.chroma_client.get_collection("pdf_docs")
            print("✅ Found existing collection")
        except:
            self.collection = self.chroma_client.create_collection("pdf_docs")
            print("✅ Created new collection")

        # Process PDF if not already done
        if self.collection.count() == 0:
            self.process_pdf()
        else:
            print(f"📚 Collection already has {self.collection.count()} chunks")

    def extract_text_from_pdf(self) -> str:
        """Extract text from PDF file using multiple fallback methods"""
        print(f"📄 Extracting text from: {self.pdf_path}")

        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        # Method 1: PyMuPDF (fastest and most reliable)
        if HAS_PYMUPDF:
            try:
                return self._extract_with_pymupdf()
            except Exception as e:
                print(f"⚠️ PyMuPDF failed: {str(e)}, trying alternative...")

        # Method 2: pdfplumber (good for complex layouts)
        if HAS_PDFPLUMBER:
            try:
                return self._extract_with_pdfplumber()
            except Exception as e:
                print(f"⚠️ pdfplumber failed: {str(e)}, trying alternative...")

        # Method 3: PyPDF2 (basic but reliable)
        if HAS_PYPDF2:
            try:
                return self._extract_with_pypdf2()
            except Exception as e:
                print(f"⚠️ PyPDF2 failed: {str(e)}")

        raise Exception("No PDF libraries available or all methods failed. Install: pip install pymupdf pdfplumber PyPDF2")

    def _extract_with_pymupdf(self) -> str:
        """Extract using PyMuPDF"""
        full_text = ""
        doc = None

        try:
            doc = pymupdf.open(self.pdf_path)
            page_count = doc.page_count

            for page_num in range(page_count):
                page = doc.load_page(page_num)
                text = page.get_text()
                full_text += f"\n--- Page {page_num + 1} ---\n{text}"

            print(f"✅ Extracted text from {page_count} pages using PyMuPDF")
            return full_text

        finally:
            if doc:
                doc.close()

    def _extract_with_pdfplumber(self) -> str:
        """Extract using pdfplumber"""
        import pdfplumber

        full_text = ""
        with pdfplumber.open(self.pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    full_text += f"\n--- Page {page_num + 1} ---\n{text}"

        print(f"✅ Extracted text from {len(pdf.pages)} pages using pdfplumber")
        return full_text

    def _extract_with_pypdf2(self) -> str:
        """Extract using PyPDF2"""
        import PyPDF2

        full_text = ""
        with open(self.pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            page_count = len(pdf_reader.pages)

            for page_num in range(page_count):
                page = pdf_reader.pages[page_num]
                text = page.extract_text()
                full_text += f"\n--- Page {page_num + 1} ---\n{text}"

        print(f"✅ Extracted text from {page_count} pages using PyPDF2")
        return full_text

    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)]', ' ', text)
        return text.strip()

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks with better semantic boundaries"""
        print("✂️ Chunking text with improved strategy...")

        # Clean the text first
        text = self.clean_text(text)

        # Try to identify section headers and important boundaries
        # Look for patterns like "Section X", "Chapter", numbered lists, etc.
        section_patterns = [
            r'\n\s*(?:Section|Chapter|Part)\s+\d+',
            r'\n\s*\d+\.\s+[A-Z]',  # Numbered sections
            r'\n\s*[A-Z][A-Z\s]+:',  # ALL CAPS headers
            r'\n\s*\d+\.\d+\s+',     # Subsections like 1.1, 2.3
        ]

        # Split into paragraphs first
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = ""
        current_chunk_sentences = []

        for paragraph in paragraphs:
            if not paragraph.strip():
                continue

            # Check if this paragraph is a section header
            is_header = any(re.search(pattern, paragraph, re.IGNORECASE) for pattern in section_patterns)

            # Split paragraph into sentences
            sentences = re.split(r'(?<=[.!?])\s+', paragraph)

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue

                # If adding this sentence would exceed chunk_size
                if len(current_chunk) + len(sentence) > self.chunk_size:
                    if current_chunk:
                        chunks.append({
                            'text': current_chunk.strip(),
                            'sentences': current_chunk_sentences.copy()
                        })

                        # Create overlap by keeping last few sentences
                        overlap_count = min(3, len(current_chunk_sentences) // 2)
                        if overlap_count > 0:
                            overlap_sentences = current_chunk_sentences[-overlap_count:]
                            current_chunk = " ".join(overlap_sentences) + " " + sentence
                            current_chunk_sentences = overlap_sentences + [sentence]
                        else:
                            current_chunk = sentence
                            current_chunk_sentences = [sentence]
                    else:
                        current_chunk = sentence
                        current_chunk_sentences = [sentence]
                else:
                    # If this is a header and we have content, start new chunk
                    if is_header and current_chunk and len(current_chunk) > 200:
                        chunks.append({
                            'text': current_chunk.strip(),
                            'sentences': current_chunk_sentences.copy()
                        })
                        current_chunk = sentence
                        current_chunk_sentences = [sentence]
                    else:
                        current_chunk += " " + sentence
                        current_chunk_sentences.append(sentence)

        # Add the last chunk
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'sentences': current_chunk_sentences.copy()
            })

        # Filter out very short chunks and extract text
        final_chunks = []
        for chunk in chunks:
            if len(chunk['text']) > 100:  # Increased minimum size
                final_chunks.append(chunk['text'])

        print(f"✅ Created {len(final_chunks)} semantic chunks")
        return final_chunks

    def process_pdf(self):
        """Extract, chunk, and index the PDF"""
        print("🔄 Processing PDF...")

        # Extract text
        full_text = self.extract_text_from_pdf()

        # Create chunks
        chunks = self.chunk_text(full_text)

        # Generate embeddings
        print("🧠 Generating embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=True)

        # Store in ChromaDB
        print("💾 Storing in vector database...")
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=chunks,
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )

        print(f"✅ Indexed {len(chunks)} chunks")

    def retrieve_relevant_chunks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve most relevant chunks using hybrid search"""
        print(f"🔍 Performing hybrid search for relevant chunks (top {top_k})...")

        # Method 1: Semantic search with embeddings
        query_embedding = self.embedder.encode([query])
        semantic_results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(top_k * 2, self.collection.count())  # Get more candidates
        )

        # Method 2: Simple keyword search
        query_keywords = set(query.lower().split())
        keyword_scores = []

        for i, doc in enumerate(semantic_results['documents'][0]):
            doc_words = set(doc.lower().split())
            # Calculate keyword overlap
            overlap = len(query_keywords.intersection(doc_words))
            keyword_score = overlap / len(query_keywords) if query_keywords else 0
            keyword_scores.append(keyword_score)

        # Method 3: Query expansion - look for related terms
        expanded_query_terms = self._expand_query(query)
        expansion_scores = []

        for doc in semantic_results['documents'][0]:
            doc_lower = doc.lower()
            expansion_score = sum(1 for term in expanded_query_terms if term in doc_lower)
            expansion_scores.append(expansion_score / len(expanded_query_terms) if expanded_query_terms else 0)

        # Combine scores with weights
        combined_chunks = []
        for i, (doc, sem_distance) in enumerate(zip(semantic_results['documents'][0], semantic_results['distances'][0])):
            semantic_score = 1 - sem_distance
            keyword_score = keyword_scores[i]
            expansion_score = expansion_scores[i]

            # Weighted combination
            combined_score = (
                0.6 * semantic_score +      # Semantic similarity (most important)
                0.3 * keyword_score +       # Keyword overlap
                0.1 * expansion_score       # Query expansion
            )

            combined_chunks.append({
                'content': doc,
                'semantic_score': semantic_score,
                'keyword_score': keyword_score,
                'expansion_score': expansion_score,
                'combined_score': combined_score,
                'rank': 0  # Will be set after sorting
            })

        # Sort by combined score and take top_k
        combined_chunks.sort(key=lambda x: x['combined_score'], reverse=True)
        final_chunks = combined_chunks[:top_k]

        # Set final ranks
        for i, chunk in enumerate(final_chunks):
            chunk['rank'] = i + 1

        print(f"✅ Retrieved {len(final_chunks)} chunks using hybrid search")
        return final_chunks

    def _expand_query(self, query: str) -> List[str]:
        """Expand query with related terms for technical documentation"""
        # Common technical synonyms and related terms
        expansions = {
            'extract': ['extraction', 'remove', 'pull', 'get', 'obtain'],
            'road': ['highway', 'street', 'pavement', 'roadway', 'route'],
            'unit': ['section', 'segment', 'part', 'component', 'element'],
            'data': ['information', 'details', 'records', 'content'],
            'process': ['procedure', 'method', 'workflow', 'steps'],
            'guide': ['manual', 'documentation', 'instructions', 'handbook'],
            'create': ['generate', 'build', 'make', 'produce'],
            'analyze': ['examine', 'review', 'assess', 'evaluate'],
            'format': ['structure', 'layout', 'arrangement', 'organization']
        }

        expanded_terms = []
        query_words = query.lower().split()

        for word in query_words:
            if word in expansions:
                expanded_terms.extend(expansions[word])

        return expanded_terms

    def query_lm_studio(self, prompt: str, model: str = None) -> str:
        """Send query to LM Studio"""
        print("🤖 Querying LM Studio...")

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Answer questions based on the provided document/pdf. If the document/pdf doesn't contain enough information to answer the question, say so clearly."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7,
            "max_tokens": 10000,
            "stream": False
        }

        if model:
            payload["model"] = model

        try:
            response = requests.post(
                self.lm_studio_url,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=60
            )
            response.raise_for_status()

            result = response.json()
            answer = result['choices'][0]['message']['content']
            print("✅ Got response from LM Studio")
            return answer

        except requests.exceptions.RequestException as e:
            return f"❌ Error connecting to LM Studio: {str(e)}\nMake sure LM Studio is running on {self.lm_studio_url}"
        except Exception as e:
            return f"❌ Error processing response: {str(e)}"

    def ask_question(self, question: str, top_k: int = 5, show_chunks: bool = False) -> Dict[str, Any]:
        """Main method to ask a question with improved RAG"""
        print(f"\n" + "="*80)
        print(f"❓ Question: {question}")
        print("="*80)

        # Retrieve relevant chunks
        chunks = self.retrieve_relevant_chunks(question, top_k)

        if show_chunks:
            print("\n📋 Retrieved chunks with scores:")
            for chunk in chunks:
                print(f"\n🔸 Rank {chunk['rank']}:")
                print(f"   Combined Score: {chunk['combined_score']:.3f}")
                print(f"   (Semantic: {chunk['semantic_score']:.3f}, Keyword: {chunk['keyword_score']:.3f}, Expansion: {chunk['expansion_score']:.3f})")
                print(f"   Preview: {chunk['content'][:300]}...")
                print(f"   {'='*60}")

        # Construct prompt with context - use more context
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(f"Context {i+1} (Score: {chunk['combined_score']:.3f}):\n{chunk['content']}")

        context = "\n\n" + "="*50 + "\n\n".join(context_parts)

        full_prompt = f"""You are analyzing technical documentation about road units extraction. Based on the following context sections, please answer the question as accurately and specifically as possible.

CONTEXT SECTIONS:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Provide a detailed, specific answer based on the context provided
- Quote relevant parts from the context when appropriate
- If multiple context sections are relevant, synthesize the information
- If the context doesn't contain enough information, clearly state what's missing
- Focus on practical, actionable information"""

        # Query LLM
        answer = self.query_lm_studio(full_prompt)

        return {
            'question': question,
            'answer': answer,
            'retrieved_chunks': chunks,
            'context_used': context
        }

def main():
    """Main function to run the RAG system"""
    # PDF path
    #pdf_path = r"C:\Users\James\OneDrive\Desktop\25003_4_Road_Units_Extraction_Guide_2-9.pdf"
    pdf_path = r"C:\Users\James\Downloads\25005_RGE_Road_Geometry_Editor_UserManual_2_0_1.pdf"

    try:
        # Initialize RAG system
        rag = PDFRagSystem(pdf_path)

        print("\n" + "🎯 RAG System Ready!" + "\n")

        # Interactive query loop
        while True:
            print("\n" + "-"*50)
            question = input("Enter your question (or 'quit' to exit): ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break

            if not question:
                continue

            # Ask question
            start_time = time.time()
            result = rag.ask_question(question, top_k=5, show_chunks=True)
            end_time = time.time()

            # Display results
            print(f"\n💡 Answer:")
            print(f"{result['answer']}")
            print(f"\n⏱️ Query time: {end_time - start_time:.2f} seconds")

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("\nMake sure:")
        print("1. The PDF file exists at the specified path")
        print("2. LM Studio is running with a model loaded")
        print("3. Required packages are installed:")
        print("   pip install chromadb sentence-transformers requests")
        print("   pip install pymupdf  # or: pip install pdfplumber PyPDF2")
        print("4. PDF is not corrupted or password protected")

if __name__ == "__main__":
    main()
