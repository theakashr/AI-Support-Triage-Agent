import re
from config import VALID_RISK_LEVELS

class RiskDetectionAgent:
    def __init__(self):
        self.high_risk_keywords = [
            "fraud", "unauthorized transaction", "stolen card", 
            "account hacked", "security issue", "account takeover", 
            "unauthorized", "stolen", "hacked", "compromise", "dispute"
        ]

    def analyze_risk(self, issue: str, subject: str, retrieved_context: str) -> str:
        # Only check the actual user input for risk, NOT the retrieved corpus
        combined_text = f"{issue} {subject}".lower()
        
        for keyword in self.high_risk_keywords:
            if re.search(r'\b' + re.escape(keyword) + r'\b', combined_text):
                return "HIGH"
                
        return "LOW"
