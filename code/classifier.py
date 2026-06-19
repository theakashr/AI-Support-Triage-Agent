import numpy as np
from collections import Counter
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_NAME, VALID_REQUEST_TYPES
from utils import read_csv, clean_text, TFIDF
import re

class ClassifierAgent:
    def __init__(self, sample_csv_path: str):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.samples = read_csv(sample_csv_path)
        
        self.reference_texts = []
        self.reference_types = []
        self.reference_areas = []
        
        for row in self.samples:
            issue = clean_text(row.get("issue", ""))
            subj = clean_text(row.get("subject", ""))
            req_type = row.get("request type", row.get("request_type", ""))
            area = row.get("product area", row.get("product_area", "general_support"))
            
            if req_type in VALID_REQUEST_TYPES:
                self.reference_texts.append(f"{subj} {issue}")
                self.reference_types.append(req_type)
                self.reference_areas.append(area)
                
        if self.reference_texts:
            self.reference_embeddings = self.model.encode(self.reference_texts, convert_to_numpy=True)
            tokenized_texts = [text.lower().split() for text in self.reference_texts]
            self.tfidf = TFIDF(tokenized_texts)
        else:
            self.reference_embeddings = None
            self.tfidf = None

    def classify_ticket(self, issue: str, subject: str, retrieved_chunks: list, dynamic_product_areas: list) -> dict:
        request_type = "invalid"
        product_area = "general_support"
        confidence_score = 0.0
        
        query_text = f"{subject} {issue}"
        query_lower = query_text.lower()
        query_tokens = query_lower.split()
        
        # --- Request Type Ensemble ---
        rt_votes = Counter()
        
        if self.reference_embeddings is not None and self.tfidf is not None:
            # 1. Semantic (SentenceTransformer)
            query_emb = self.model.encode([query_text], convert_to_numpy=True)[0]
            norms = np.linalg.norm(self.reference_embeddings, axis=1) * np.linalg.norm(query_emb)
            norms[norms == 0] = 1e-10 
            sem_sims = np.dot(self.reference_embeddings, query_emb) / norms
            
            top_sem_idx = np.argmax(sem_sims)
            rt_votes[self.reference_types[top_sem_idx]] += sem_sims[top_sem_idx] * 1.5
            
            # 2. Keyword TF-IDF
            query_vec = self.tfidf.get_query_vector(query_tokens)
            tfidf_scores = [self.tfidf.cosine_similarity(query_vec, self.tfidf.get_doc_vector(i)) for i in range(len(self.reference_texts))]
            top_tfidf_idx = np.argmax(tfidf_scores)
            rt_votes[self.reference_types[top_tfidf_idx]] += tfidf_scores[top_tfidf_idx] * 1.0
            
            # 3. Explicit Keyword Rules
            if re.search(r'\b(bug|broken|error|crash|fail)\b', query_lower):
                rt_votes["bug"] += 1.0
            if re.search(r'\b(add|feature|request|suggest|improve)\b', query_lower):
                rt_votes["feature_request"] += 1.0
                
            # Resolve Request Type Ensemble
            if rt_votes:
                best_type, _ = rt_votes.most_common(1)[0]
                request_type = best_type
                
            confidence_score = min(100.0, float(max(60.0, sem_sims[top_sem_idx] * 100 * 1.2)))
            nearest_sample_area = self.reference_areas[top_sem_idx]
        else:
            nearest_sample_area = "general_support"

        # --- Product Area Ensemble ---
        pa_votes = Counter()
        
        # 1. Retrieved Chunks Categories
        if retrieved_chunks:
            for chunk in retrieved_chunks:
                cat = chunk.get("category", "general_support")
                hybrid_score = chunk.get("hybrid_score", 0.0)
                pa_votes[cat] += hybrid_score * 2.0
                
        # 2. Keyword Rules (if category explicitly mentioned)
        for area in dynamic_product_areas:
            if area in query_lower:
                pa_votes[area] += 2.0
                
        # 3. Nearest Sample Memory
        if nearest_sample_area != "general_support":
            pa_votes[nearest_sample_area] += 1.5
            
        if pa_votes:
            # Pick highest vote
            best_cat = max(pa_votes.items(), key=lambda x: x[1])[0]
            if best_cat != "general_support" or len(pa_votes) == 1:
                product_area = best_cat
            else:
                del pa_votes["general_support"]
                if pa_votes:
                    best_alt = max(pa_votes.items(), key=lambda x: x[1])[0]
                    product_area = best_alt

        return {
            "request_type": request_type,
            "product_area": product_area,
            "confidence_score": confidence_score
        }
