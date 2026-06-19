class ConfidenceAgent:
    def calculate_confidence(self, class_conf: float, ret_conf: float, resp_conf: float, category_agreement: bool, category_disagreement: bool) -> float:
        """
        Phase 8: Confidence Calibration
        Weighted Average: 0.3 Class + 0.4 Ret + 0.15 Cov + 0.15 Agreement
        Range strictly bounded to 55-98.
        """
        class_conf = max(0.0, min(100.0, class_conf))
        ret_conf = max(0.0, min(100.0, ret_conf))
        resp_conf = max(0.0, min(100.0, resp_conf))
        
        agreement_score = 100.0 if category_agreement else (0.0 if category_disagreement else 50.0)
        
        final_confidence = (0.30 * class_conf) + (0.40 * ret_conf) + (0.15 * resp_conf) + (0.15 * agreement_score)
        
        # Scale to ensure HackerRank range 55-98%
        # Maps 0-100 to 55-98
        scaled = 55.0 + (final_confidence / 100.0) * (98.0 - 55.0)
        return round(scaled, 2)

    def calculate_retrieval_confidence(self, normalized_scores: list) -> float:
        if not normalized_scores:
            return 0.0
        best_score = max(normalized_scores)
        conf = min(100.0, max(10.0, best_score * 120.0))
        return conf
