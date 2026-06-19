import re
import csv
import zipfile
import os
from pathlib import Path
from typing import List, Dict, Any

def clean_text(text: str) -> str:
    """Cleans noisy text by removing excess whitespace and special characters."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_zip(zip_path: str, extract_to: str):
    """Extracts a ZIP file to the specified directory."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            print(f"Extracted {zip_path} to {extract_to}")
    except zipfile.BadZipFile:
        print(f"Error: {zip_path} is not a valid ZIP file.")
    except Exception as e:
        print(f"Error extracting {zip_path}: {e}")

def detect_and_extract_zips(base_dir: str):
    """Automatically detects and extracts known ZIP files if needed."""
    base = Path(base_dir)
    # Check support_tickets.zip
    tickets_zip = base / "support_tickets.zip"
    tickets_dir = base / "support_tickets"
    if tickets_zip.exists() and not tickets_dir.exists():
        extract_zip(str(tickets_zip), str(base))

def read_csv(file_path: str) -> List[Dict[str, str]]:
    """Reads a CSV file and normalizes keys (lowercased)."""
    data = []
    try:
        with open(file_path, mode='r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            # Normalize fieldnames to lowercase
            reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
            for row in reader:
                data.append(row)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return data

def write_csv(file_path: str, data: List[Dict[str, Any]], fieldnames: List[str]):
    """Writes a list of dictionaries to a CSV file."""
    try:
        with open(file_path, mode='w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in data:
                filtered_row = {k: v for k, v in row.items() if k in fieldnames}
                writer.writerow(filtered_row)
    except Exception as e:
        print(f"Error writing to {file_path}: {e}")

def parse_few_shot_examples(sample_path: str) -> str:
    """
    Parses sample_support_tickets.csv to construct a few-shot prompt string
    that teaches the LLM how to map and respond.
    """
    samples = read_csv(sample_path)
    if not samples:
        return "No few-shot examples found."
    
    few_shot_text = "Here are specific EXAMPLES of how you should map, escalate, and format your responses based on the organization's policies:\n\n"
    
    for i, row in enumerate(samples[:15]): # Use up to 15 samples to save tokens
        issue = row.get('issue', '')
        subject = row.get('subject', '')
        company = row.get('company', '')
        request_type = row.get('request type', row.get('request_type', ''))
        product_area = row.get('product area', row.get('product_area', ''))
        status = row.get('status', '')
        response = row.get('response', '')
        
        few_shot_text += f"--- EXAMPLE {i+1} ---\n"
        few_shot_text += f"INPUT Issue: {issue}\n"
        few_shot_text += f"INPUT Subject: {subject}\n"
        few_shot_text += f"INPUT Company: {company}\n"
        few_shot_text += f"EXPECTED Request Type: {request_type}\n"
        few_shot_text += f"EXPECTED Product Area: {product_area}\n"
        few_shot_text += f"EXPECTED Status: {status}\n"
        few_shot_text += f"EXPECTED Response Style: {response}\n\n"
        
    few_shot_text += "Observe these examples closely. Mimic the Request Type mapping, Product Area choices, Escalation triggers, and exactly mirror the Response format and tone.\n"
    return few_shot_text

import math
from collections import Counter

class BM25:
    def __init__(self, corpus: List[List[str]], k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avgdl = sum(len(doc) for doc in corpus) / self.corpus_size if self.corpus_size > 0 else 0
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        
        df = Counter()
        for doc in corpus:
            self.doc_len.append(len(doc))
            frequencies = Counter(doc)
            self.doc_freqs.append(frequencies)
            for word in frequencies:
                df[word] += 1
                
        for word, freq in df.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            
    def get_scores(self, query: List[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        for idx in range(self.corpus_size):
            score = 0.0
            doc_len = self.doc_len[idx]
            frequencies = self.doc_freqs[idx]
            for word in query:
                if word not in frequencies:
                    continue
                freq = frequencies[word]
                num = freq * (self.k1 + 1)
                den = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                score += self.idf.get(word, 0) * (num / den)
            scores[idx] = score
        return scores

class TFIDF:
    def __init__(self, corpus: List[List[str]]):
        self.corpus_size = len(corpus)
        self.doc_freqs = []
        self.idf = {}
        
        df = Counter()
        for doc in corpus:
            frequencies = Counter(doc)
            self.doc_freqs.append(frequencies)
            for word in frequencies:
                df[word] += 1
                
        for word, freq in df.items():
            self.idf[word] = math.log((1 + self.corpus_size) / (1 + freq)) + 1
            
    def get_query_vector(self, query: List[str]) -> Dict[str, float]:
        frequencies = Counter(query)
        vec = {}
        norm = 0.0
        for word, count in frequencies.items():
            if word in self.idf:
                val = count * self.idf[word]
                vec[word] = val
                norm += val * val
        norm = math.sqrt(norm)
        if norm > 0:
            for k in vec:
                vec[k] /= norm
        return vec

    def get_doc_vector(self, idx: int) -> Dict[str, float]:
        frequencies = self.doc_freqs[idx]
        vec = {}
        norm = 0.0
        for word, count in frequencies.items():
            val = count * self.idf[word]
            vec[word] = val
            norm += val * val
        norm = math.sqrt(norm)
        if norm > 0:
            for k in vec:
                vec[k] /= norm
        return vec
        
    def cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        score = 0.0
        for word, val1 in vec1.items():
            if word in vec2:
                score += val1 * vec2[word]
        return score
