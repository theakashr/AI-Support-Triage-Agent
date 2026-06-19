class ExplainabilityAgent:
    def evaluate(self, risk_level: str, confidence: float, is_answered: bool, retrieved_chunks_count: int, request_type: str, issue: str) -> dict:
        status = "escalated"
        justification = "System fallback."
        
        issue_lower = issue.lower()
        
        # Phase 7: Status Calibration (Escalate if < 60, Reply >= 60)
        if risk_level in ["HIGH", "CRITICAL"]:
            status = "escalated"
            if "dispute" in issue_lower or "payment" in issue_lower:
                justification = "Payment dispute detected."
            elif "fraud" in issue_lower or "unauthorized" in issue_lower or "stolen" in issue_lower:
                justification = "Fraud or unauthorized access reported."
            else:
                justification = "Security issue requires escalation."
        elif not is_answered or retrieved_chunks_count == 0:
            status = "escalated"
            justification = "No support documentation available."
        elif confidence < 60:
            status = "escalated"
            justification = "Request outside supported scope."
        elif confidence >= 60 and risk_level == "LOW":
            status = "replied"
            if confidence >= 85:
                justification = "Issue matched known support workflow."
            else:
                justification = "Relevant support documentation found."
        else:
            status = "escalated"
            justification = "Request outside supported scope."
            
        return {
            "status": status,
            "justification": justification
        }
