import datetime
from config import LOG_FILE

class AuditLogger:
    def __init__(self):
        self.log_file = LOG_FILE

    def log_ticket_processing(self, ticket_id: str, issue: str, retrieved_docs: list,
                              classification: dict, risk: str, confidence: float,
                              status: str, response: str, reason: str):
        """Logs the processing details of a single ticket including retrieval debugging."""
        timestamp = datetime.datetime.now().isoformat()
        
        log_entry = [
            f"--- [Timestamp: {timestamp}] Ticket ID: {ticket_id} ---",
            f"Issue: {issue}",
            f"Classification (Domain, Product Area, Type): {classification}",
            f"Risk Level: {risk}",
            f"Confidence Score: {confidence:.2f}%",
            f"Status Decision: {status}",
            f"Escalation Reason / Justification: {reason}",
            f"Response: {response}",
            "Top Retrieved Documents & Similarity Scores:"
        ]
        
        for idx, doc in enumerate(retrieved_docs):
            dist = doc.get("semantic_distance", 0.0)
            score = doc.get("hybrid_score", 0.0)
            src = doc.get("source", "Unknown")
            cat = doc.get("category", "Unknown")
            log_entry.append(f"  {idx+1}. [Source: {src} | Cat: {cat}] Distance: {dist:.4f} | Hybrid Score: {score:.4f}")
            
        log_entry.append("--------------------------------------------------\n")
        
        try:
            with open(self.log_file, mode='a', encoding='utf-8') as f:
                f.write('\n'.join(log_entry))
        except Exception as e:
            pass
