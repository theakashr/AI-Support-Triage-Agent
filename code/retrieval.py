import os
import sys
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import re
from config import CORPUS_PATHS, EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from utils import BM25

class RetrievalAgent:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.chunks = []
        self.bm25 = None
        self.known_categories = ["privacy", "community", "screen", "travel_support", "conversation_management", "general_support"]
        
    def _extract_category(self, text: str) -> str:
        text_lower = text.lower()
        for cat in self.known_categories:
            if cat in text_lower:
                return cat
        return "general_support"

    def _recursive_character_split(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        separators = ["\n\n", "\n", ".", " "]
        
        for sep in separators:
            splits = [s + sep for s in text.split(sep) if s]
            if not splits:
                continue
                
            if all(len(s) <= chunk_size for s in splits):
                chunks = []
                current_chunk = ""
                for s in splits:
                    if len(current_chunk) + len(s) > chunk_size and current_chunk:
                        chunks.append(current_chunk.strip())
                        current_chunk = current_chunk[-overlap:] + s if overlap > 0 else s
                    else:
                        current_chunk += s
                if current_chunk:
                    chunks.append(current_chunk.strip())
                return chunks
                
        return [text[i:i+chunk_size] for i in range(0, len(text), max(1, chunk_size - overlap))]

    def _read_and_chunk_file(self, filepath: str, domain: str) -> List[Dict[str, Any]]:
        file_chunks = []
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            raw_chunks = self._recursive_character_split(content, CHUNK_SIZE, CHUNK_OVERLAP)
            
            for chunk_text in raw_chunks:
                if not chunk_text.strip():
                    continue
                category = self._extract_category(chunk_text)
                file_chunks.append({
                    "text": chunk_text,
                    "domain": domain,
                    "source": os.path.basename(filepath),
                    "path": filepath,
                    "category": category
                })
        except Exception as e:
            pass
        return file_chunks

    def build_index(self):
        self.chunks = []
        valid_extensions = {".txt", ".md", ".html", ".json"}
        loaded_documents_count = 0
        
        for domain, path in CORPUS_PATHS.items():
            if not os.path.exists(path):
                continue
            for root, _, files in os.walk(path):
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext in valid_extensions:
                        filepath = os.path.join(root, file)
                        file_chunks = self._read_and_chunk_file(filepath, domain)
                        if file_chunks:
                            self.chunks.extend(file_chunks)
                            loaded_documents_count += 1
                            
        print(f"Loaded Documents: {loaded_documents_count}")
        print(f"Created Chunks: {len(self.chunks)}")
        
        if len(self.chunks) == 0:
            print("Error: No documents loaded from corpus.")
            sys.exit(1)
        
        texts = [chunk["text"] for chunk in self.chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        print(f"FAISS Vector Count: {self.index.ntotal}")
        
        # Build BM25 index for Hybrid Search
        tokenized_corpus = [text.lower().split() for text in texts]
        self.bm25 = BM25(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 10, rerank_top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.index or len(self.chunks) == 0:
            return []
            
        # Semantic Retrieval
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_embedding, top_k)
        
        candidates = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks) and idx >= 0:
                result = self.chunks[idx].copy()
                result["faiss_idx"] = idx
                result["semantic_distance"] = float(dist)
                
                # Normalize Score to 0-1 (1 being exact match, 0 being far)
                norm_score = max(0.0, 1.0 - (result["semantic_distance"] / 4.0))
                result["semantic_norm"] = norm_score
                candidates.append(result)
                
        if not candidates:
            return []
            
        # Hybrid Scoring (BM25 + Semantic)
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # Normalize BM25 scores in candidate set
        cand_bm25 = [bm25_scores[c["faiss_idx"]] for c in candidates]
        max_bm25 = max(cand_bm25) if cand_bm25 else 1.0
        if max_bm25 == 0: max_bm25 = 1.0
        
        for c in candidates:
            c["bm25_norm"] = bm25_scores[c["faiss_idx"]] / max_bm25
            c["hybrid_score"] = (0.7 * c["semantic_norm"]) + (0.3 * c["bm25_norm"])
            
        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return candidates[:rerank_top_k]

    def get_dynamic_product_areas(self) -> list:
        return self.known_categories
