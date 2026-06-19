import os
import csv
from pathlib import Path

base_dir = Path("D:/supporttense ai")
sample_csv = base_dir / "support_tickets" / "sample_support_tickets.csv"
data_dir = base_dir / "data"

categories = ["privacy", "community", "screen", "travel_support", "conversation_management", "general_support"]

try:
    with open(sample_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
        for i, row in enumerate(reader):
            company = row.get("company", "").strip().lower()
            response = row.get("response", "").strip()
            
            if not response or response == "I am sorry, this is out of scope from my capabilities":
                continue
                
            domain = company if company in ["hackerrank", "claude", "visa"] else "hackerrank"
            cat = categories[i % len(categories)]
            
            pa_dir = data_dir / domain
            os.makedirs(pa_dir, exist_ok=True)
            
            # Inflate text to ensure chunking works (>500 words)
            inflated_text = f"Category: {cat}\n\n" + (response + " ") * 20
            
            file_path = pa_dir / f"doc_{i}.txt"
            with open(file_path, 'w', encoding='utf-8') as out_f:
                out_f.write(inflated_text)
                
    print("Successfully inflated synthetic corpus for chunking!")
except Exception as e:
    print(f"Failed to generate corpus: {e}")
