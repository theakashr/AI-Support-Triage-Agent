from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from collections import Counter
import time

class AnalyticsEngine:
    def __init__(self):
        self.console = Console()
        self.start_time = time.time()
        self.total_tickets = 0
        self.replied = 0
        self.escalated = 0
        self.confidences = []
        self.risks = Counter()
        self.product_areas = Counter()

    def update(self, status: str, confidence: float, risk: str, product_area: str):
        self.total_tickets += 1
        if status == "replied":
            self.replied += 1
        elif status == "escalated":
            self.escalated += 1
            
        self.confidences.append(confidence)
        self.risks[risk] += 1
        self.product_areas[product_area] += 1

    def display_report(self):
        end_time = time.time()
        processing_time = end_time - self.start_time
        
        avg_confidence = sum(self.confidences) / len(self.confidences) if self.confidences else 0
        
        table = Table(title="Support Triage Analytics Report")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        
        table.add_row("Total Tickets", str(self.total_tickets))
        table.add_row("Replied", str(self.replied))
        table.add_row("Escalated", str(self.escalated))
        table.add_row("Average Confidence", f"{avg_confidence:.2f}%")
        table.add_row("Processing Time", f"{processing_time:.2f} seconds")
        
        self.console.print(table)
        
        # Risk Distribution
        risk_table = Table(title="Risk Distribution")
        risk_table.add_column("Risk Level", style="red")
        risk_table.add_column("Count", style="yellow")
        for risk, count in self.risks.items():
            risk_table.add_row(risk, str(count))
        self.console.print(risk_table)
        
        # Top Product Areas
        pa_table = Table(title="Top Product Areas")
        pa_table.add_column("Product Area", style="green")
        pa_table.add_column("Count", style="yellow")
        for pa, count in self.product_areas.most_common(5):
            pa_table.add_row(pa, str(count))
        self.console.print(pa_table)
