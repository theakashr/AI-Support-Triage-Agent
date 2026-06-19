import re
from utils import TFIDF

class ResponseAgent:
    def __init__(self):
        pass

    def generate_response(self, issue: str, retrieved_chunks: list) -> dict:
        if not retrieved_chunks:
            return {
                "response": "I am sorry, this is out of scope from my capabilities.",
                "is_answered": False,
                "confidence_score": 0.0
            }
            
        best_norm_score = 0.0
        all_sentences = []
        
        for chunk in retrieved_chunks[:5]:
            raw_text = chunk["text"]
            norm_score = chunk.get("hybrid_score", chunk.get("normalized_score", 0.0))
            if norm_score > best_norm_score:
                best_norm_score = norm_score
                
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw_text) if len(s.strip()) > 15]
            all_sentences.extend(sentences)
            
        if best_norm_score < 0.2:
            return {
                "response": "I am sorry, this is out of scope from my capabilities.",
                "is_answered": False,
                "confidence_score": 0.0
            }
            
        # Deduplicate sentences early
        unique_sentences = list(dict.fromkeys(all_sentences))
        
        if not unique_sentences:
            return {
                "response": "I am sorry, this is out of scope from my capabilities.",
                "is_answered": False,
                "confidence_score": 0.0
            }
            
        # Rank sentences using TF-IDF against the issue
        tokenized_sentences = [s.lower().split() for s in unique_sentences]
        tfidf = TFIDF(tokenized_sentences)
        query_vec = tfidf.get_query_vector(issue.lower().split())
        
        sentence_scores = []
        for i in range(len(unique_sentences)):
            score = tfidf.cosine_similarity(query_vec, tfidf.get_doc_vector(i))
            sentence_scores.append((score, unique_sentences[i]))
            
        # Sort by score descending
        sentence_scores.sort(key=lambda x: x[0], reverse=True)
        
        # Pick top 3 sentences
        top_sentences = [s[1] for s in sentence_scores[:3]]
        response_text = " ".join(top_sentences)
        
        conf = min(100.0, max(10.0, best_norm_score * 130.0))
        
        return {
            "response": response_text.strip(),
            "is_answered": True,
            "confidence_score": conf
        }
