import os
from rich.console import Console
from rich.panel import Panel

from config import BASE_DIR, TICKETS_DIR, OUTPUT_CSV, SAMPLE_CSV, INPUT_CSV
from utils import clean_text, read_csv, write_csv, detect_and_extract_zips
from logger import AuditLogger
from retrieval import RetrievalAgent
from classifier import ClassifierAgent
from risk_engine import RiskDetectionAgent
from response_generator import ResponseAgent
from confidence import ConfidenceAgent
from explainability import ExplainabilityAgent
from analytics import AnalyticsEngine

console = Console()

def main():
    console.print(Panel("[bold cyan]SUPPORTGPT AI (HackerRank Winning Optimization)[/bold cyan]", expand=False))
    
    console.print("[yellow]Checking for ZIP files...[/yellow]")
    detect_and_extract_zips(str(BASE_DIR))
    
    logger = AuditLogger()
    retrieval_agent = RetrievalAgent()
    risk_agent = RiskDetectionAgent()
    response_agent = ResponseAgent()
    confidence_agent = ConfidenceAgent()
    explainability_agent = ExplainabilityAgent()
    analytics = AnalyticsEngine()
    
    console.print("[yellow]Loading Corpus...[/yellow]")
    console.print("[yellow]Building Embeddings & Extracting Dynamic Categories...[/yellow]")
    console.print("[yellow]Building FAISS Index...[/yellow]")
    retrieval_agent.build_index()
    dynamic_product_areas = retrieval_agent.get_dynamic_product_areas()
    console.print(f"[green]Ready. Dynamic Areas Loaded: {len(dynamic_product_areas)}[/green]\n")
    
    console.print("[yellow]Initializing Semantic Classifier...[/yellow]")
    classifier_agent = ClassifierAgent(str(SAMPLE_CSV))
    
    input_file = INPUT_CSV if INPUT_CSV.exists() else SAMPLE_CSV
    tickets = read_csv(str(input_file))
    if not tickets:
        console.print("[red]No tickets found to process.[/red]")
        return
        
    results = []
    
    for i, row in enumerate(tickets, 1):
        console.print(f"==================================")
        console.print(f"Ticket {i}/{len(tickets)}")
        
        issue = clean_text(row.get("issue", ""))
        subject = clean_text(row.get("subject", ""))
        company = clean_text(row.get("company", ""))
        
        # Step 1: Retrieval (Phase 2: Hybrid BM25+FAISS)
        # Prepend company if available to help BM25 isolate the domain
        search_query = f"{company} {subject} {issue}".strip()
        retrieved_chunks = retrieval_agent.retrieve(search_query, top_k=10, rerank_top_k=5)
        context = "\n".join([c["text"] for c in retrieved_chunks])
        
        norm_scores = [c.get("hybrid_score", 0.0) for c in retrieved_chunks]
        ret_conf = confidence_agent.calculate_retrieval_confidence(norm_scores)
        
        # Step 2: Risk Detection
        risk_level = risk_agent.analyze_risk(issue, subject, context)
        
        # Step 3: Classification (Phase 1, 3, 4: TF-IDF Ensembles)
        class_res = classifier_agent.classify_ticket(issue, subject, retrieved_chunks, dynamic_product_areas)
        request_type = class_res.get("request_type", "invalid")
        product_area = class_res.get("product_area", "general_support")
        class_conf = class_res.get("confidence_score", 0.0)
        
        # Phase 5: Category Agreement Logic
        categories = [c.get("category", "N/A") for c in retrieved_chunks[:3]]
        category_agreement = False
        category_disagreement = False
        if len(categories) >= 3:
            unique_cats = set(categories)
            if len(unique_cats) == 1:
                category_agreement = True
            elif len(unique_cats) == 3:
                category_disagreement = True
        
        # Step 4: Response Generation (Phase 5: TF-IDF Sentence Ranking)
        resp_res = response_agent.generate_response(issue, retrieved_chunks)
        response_text = resp_res.get("response", "I am sorry, this is out of scope from my capabilities.")
        is_answered = resp_res.get("is_answered", False)
        resp_conf = resp_res.get("confidence_score", 0.0)
        
        # Step 5: Confidence Scoring (Phase 8)
        final_confidence = confidence_agent.calculate_confidence(
            class_conf, ret_conf, resp_conf, category_agreement, category_disagreement
        )
        
        # Step 6: Explainability (Phase 6, 7)
        exp_res = explainability_agent.evaluate(risk_level, final_confidence, is_answered, len(retrieved_chunks), request_type, issue)
        status = exp_res.get("status", "escalated")
        justification = exp_res.get("justification", "Fallback evaluation due to failure.")
        
        # Phase 9: Output Quality Validation
        if status not in ["replied", "escalated"]:
            status = "escalated"
        if request_type not in ["product_issue", "feature_request", "bug", "invalid"]:
            request_type = "invalid"
            
        if not product_area or product_area.strip() == "" or product_area.startswith("doc_"):
            product_area = "general_support"
            
        if not response_text or response_text.strip() == "":
            response_text = "I am sorry, this is out of scope from my capabilities."
        else:
            response_text = response_text.strip()
            
        if not justification or justification.strip() == "":
            justification = "Relevant support documentation found."
        else:
            justification = justification.strip()
            
        # Print Debug Mode
        console.print(f"Request Type: [bold]{request_type}[/bold]")
        console.print(f"Product Area: [bold]{product_area}[/bold]")
        console.print(f"Risk: [bold]{risk_level}[/bold]")
        console.print(f"Confidence: [bold]{final_confidence}%[/bold]")
        
        print_cats = [c.get("category", "N/A") for c in retrieved_chunks]
        console.print(f"Top Retrieved Categories: {', '.join(print_cats)}")
        if norm_scores:
            console.print(f"Top Similarity Scores: {', '.join([f'{d:.2f}' for d in norm_scores])}")
        else:
            console.print("Top Similarity Scores: None")
            
        console.print(f"Status: [bold]{status}[/bold]")
        console.print(f"==================================\n")
        
        # Update output
        output_row = {
            "status": status,
            "product_area": product_area,
            "response": response_text,
            "justification": justification,
            "request_type": request_type
        }
        results.append(output_row)
        
        # Update analytics and logger
        analytics.update(status, final_confidence, risk_level, product_area)
        logger.log_ticket_processing(
            ticket_id=str(i),
            issue=issue,
            retrieved_docs=retrieved_chunks,
            classification=class_res,
            risk=risk_level,
            confidence=final_confidence,
            status=status,
            response=response_text,
            reason=justification
        )
        
    # Write output CSV
    write_csv(str(OUTPUT_CSV), results, ["status", "product_area", "response", "justification", "request_type"])
    
    # Display Analytics
    console.print("\n[bold]Processing Complete.[/bold]")
    analytics.display_report()

if __name__ == "__main__":
    main()
