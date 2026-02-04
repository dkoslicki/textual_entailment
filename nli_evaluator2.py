#!/usr/bin/env python3
"""
NLI-based Triple Verification Evaluator

This script evaluates the performance of using a biomedical NLI model
to verify whether semantic triples are supported by PubMed abstracts.

It reuses components from the LLM_PMID_Checker repository for synonym
resolution and abstract fetching.

Usage:
    python nli_evaluator.py --test_data path/to/test_data.tsv --output results.json

Requirements:
    pip install transformers torch pandas scikit-learn requests tqdm nltk

Author: Adapted for CATRAX/Translator project
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

import pandas as pd
import requests
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import nltk

# Download punkt tokenizer for sentence splitting
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

from nltk.tokenize import sent_tokenize


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class Config:
    """Configuration for the NLI evaluator."""
    # Model settings
    model_name: str = "pritamdeka/PubMedBERT-MNLI-MedNLI"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_length: int = 512
    
    # Entailment threshold - score above this = supported
    entailment_threshold: float = 0.5
    
    # NCBI settings
    ncbi_email: str = "your.email@example.com"  # Change this!
    ncbi_api_key: Optional[str] = None
    
    # API endpoints for synonym resolution
    node_norm_url: str = "https://nodenormalization-sri.renci.org/1.4/get_normalized_nodes"
    arax_entity_url: str = "https://arax.ncats.io/api/arax/v1.4/entity"
    
    # Strategy for combining sentence-level results
    # Options: "max" (any sentence supports), "mean", "threshold_count"
    aggregation_strategy: str = "max"
    
    # For threshold_count strategy: minimum sentences needed
    min_supporting_sentences: int = 1
    
    # Verbose output
    verbose: bool = False


# ============================================================================
# Synonym Resolution (simplified, API-based)
# ============================================================================

class SynonymResolver:
    """Resolves entity names to their synonyms using Node Normalization API."""
    
    def __init__(self, config: Config):
        self.config = config
        self._cache: Dict[str, List[str]] = {}
        self.session = requests.Session()
    
    def _preprocess_name(self, name: str) -> str:
        """Remove problematic characters from entity names."""
        if not name:
            return name
        # Remove bracketed content like [Chemical/Ingredient]
        cleaned = re.sub(r'\s*\[.*?\]', '', name)
        # Remove commas and slashes, normalize whitespace
        cleaned = cleaned.replace(', ', ' ').replace('/ ', ' ')
        cleaned = ' '.join(cleaned.split())
        return cleaned
    
    def get_synonyms(self, entity_name: str, entity_curie: Optional[str] = None) -> List[str]:
        """
        Get synonyms for an entity using Node Normalization API.
        
        Args:
            entity_name: The primary name of the entity
            entity_curie: Optional CURIE (e.g., "NCBIGene:6495")
            
        Returns:
            List of synonym names including the original name
        """
        cache_key = entity_curie or entity_name
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        synonyms = set()
        cleaned_name = self._preprocess_name(entity_name)
        synonyms.add(cleaned_name.lower())
        synonyms.add(entity_name.lower())
        
        # Try Node Normalization API with CURIE
        if entity_curie:
            try:
                nn_synonyms = self._get_node_norm_synonyms(entity_curie)
                synonyms.update(s.lower() for s in nn_synonyms)
            except Exception as e:
                if self.config.verbose:
                    print(f"Warning: Node Normalization failed for {entity_curie}: {e}")
        
        # If no CURIE or few synonyms, try name-based lookup via ARAX
        if len(synonyms) < 3:
            try:
                curie = self._name_to_curie(cleaned_name)
                if curie:
                    nn_synonyms = self._get_node_norm_synonyms(curie)
                    synonyms.update(s.lower() for s in nn_synonyms)
            except Exception as e:
                if self.config.verbose:
                    print(f"Warning: Name lookup failed for {entity_name}: {e}")
        
        result = list(synonyms)
        self._cache[cache_key] = result
        return result
    
    def _get_node_norm_synonyms(self, curie: str) -> List[str]:
        """Query Node Normalization API for synonyms."""
        try:
            response = self.session.get(
                self.config.node_norm_url,
                params={"curie": curie, "conflate": "true"},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            if curie in data and data[curie]:
                node_data = data[curie]
                synonyms = []
                
                # Get primary label
                if "id" in node_data and "label" in node_data["id"]:
                    synonyms.append(node_data["id"]["label"])
                
                # Get all equivalent identifiers' labels
                if "equivalent_identifiers" in node_data:
                    for eq_id in node_data["equivalent_identifiers"]:
                        if "label" in eq_id and eq_id["label"]:
                            synonyms.append(eq_id["label"])
                
                return synonyms
        except Exception:
            pass
        return []
    
    def _name_to_curie(self, name: str) -> Optional[str]:
        """Try to convert a name to a CURIE using ARAX entity endpoint."""
        try:
            response = self.session.get(
                self.config.arax_entity_url,
                params={"q": name},
                timeout=30
            )
            if response.status_code == 200:
                data = response.json()
                if data and name in data and data[name]:
                    return data[name].get("id", {}).get("identifier")
        except Exception:
            pass
        return None


# ============================================================================
# Abstract Fetcher (using NCBI E-utilities)
# ============================================================================

class AbstractFetcher:
    """Fetches PubMed abstracts using NCBI E-utilities."""
    
    def __init__(self, config: Config):
        self.config = config
        self._cache: Dict[str, dict] = {}
        self.session = requests.Session()
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    def fetch_abstract(self, pmid: str) -> Optional[dict]:
        """
        Fetch abstract text for a given PMID.
        
        Args:
            pmid: PubMed ID (with or without "PMID:" prefix)
            
        Returns:
            Dict with 'title' and 'abstract' keys, or None if not found
        """
        # Normalize PMID
        pmid = str(pmid).replace("PMID:", "").strip()
        
        if pmid in self._cache:
            return self._cache[pmid]
        
        try:
            params = {
                "db": "pubmed",
                "id": pmid,
                "rettype": "abstract",
                "retmode": "xml",
                "email": self.config.ncbi_email,
            }
            if self.config.ncbi_api_key:
                params["api_key"] = self.config.ncbi_api_key
            
            response = self.session.get(
                f"{self.base_url}/efetch.fcgi",
                params=params,
                timeout=30
            )
            response.raise_for_status()
            
            # Parse XML response
            import xml.etree.ElementTree as ET
            root = ET.fromstring(response.content)
            
            # Extract title
            title_elem = root.find('.//ArticleTitle')
            title = ''.join(title_elem.itertext()).strip() if title_elem is not None else ""
            
            # Extract abstract
            abstract_elems = root.findall('.//AbstractText')
            abstract_parts = []
            for elem in abstract_elems:
                text = ''.join(elem.itertext()).strip()
                if text:
                    label = elem.get('Label', '')
                    if label:
                        abstract_parts.append(f"{label}: {text}")
                    else:
                        abstract_parts.append(text)
            
            abstract = ' '.join(abstract_parts) if abstract_parts else ""
            
            result = {"title": title, "abstract": abstract, "pmid": pmid}
            self._cache[pmid] = result
            return result
            
        except Exception as e:
            if self.config.verbose:
                print(f"Error fetching PMID {pmid}: {e}")
            return None
    
    def fetch_abstracts_batch(self, pmids: List[str]) -> Dict[str, dict]:
        """Fetch multiple abstracts efficiently."""
        results = {}
        
        # Check cache first
        uncached = []
        for pmid in pmids:
            pmid_clean = str(pmid).replace("PMID:", "").strip()
            if pmid_clean in self._cache:
                results[pmid_clean] = self._cache[pmid_clean]
            else:
                uncached.append(pmid_clean)
        
        if not uncached:
            return results
        
        # Batch fetch uncached PMIDs (up to 200 at a time per NCBI guidelines)
        batch_size = 200
        for i in range(0, len(uncached), batch_size):
            batch = uncached[i:i+batch_size]
            try:
                params = {
                    "db": "pubmed",
                    "id": ",".join(batch),
                    "rettype": "abstract",
                    "retmode": "xml",
                    "email": self.config.ncbi_email,
                }
                if self.config.ncbi_api_key:
                    params["api_key"] = self.config.ncbi_api_key
                
                response = self.session.get(
                    f"{self.base_url}/efetch.fcgi",
                    params=params,
                    timeout=60
                )
                response.raise_for_status()
                
                import xml.etree.ElementTree as ET
                root = ET.fromstring(response.content)
                
                for article in root.findall('.//PubmedArticle'):
                    try:
                        pmid_elem = article.find('.//PMID')
                        pmid = pmid_elem.text if pmid_elem is not None else ""
                        if not pmid:
                            continue
                        
                        title_elem = article.find('.//ArticleTitle')
                        title = ''.join(title_elem.itertext()).strip() if title_elem is not None else ""
                        
                        abstract_elems = article.findall('.//AbstractText')
                        abstract_parts = []
                        for elem in abstract_elems:
                            text = ''.join(elem.itertext()).strip()
                            if text:
                                label = elem.get('Label', '')
                                if label:
                                    abstract_parts.append(f"{label}: {text}")
                                else:
                                    abstract_parts.append(text)
                        
                        abstract = ' '.join(abstract_parts)
                        
                        result = {"title": title, "abstract": abstract, "pmid": pmid}
                        self._cache[pmid] = result
                        results[pmid] = result
                        
                    except Exception:
                        continue
                
                # Rate limiting
                time.sleep(0.34)  # ~3 requests per second without API key
                
            except Exception as e:
                if self.config.verbose:
                    print(f"Error in batch fetch: {e}")
        
        return results


# ============================================================================
# NLI Evaluator
# ============================================================================

class NLIEvaluator:
    """Evaluates triples against abstracts using NLI."""
    
    def __init__(self, config: Config):
        self.config = config
        
        print(f"Loading NLI model: {config.model_name}")
        print(f"Device: {config.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=3
        )
        self.model.to(config.device)
        self.model.eval()
        
        # Label mapping for this model
        # PubMedBERT-MNLI-MedNLI: 0=contradiction, 1=entailment, 2=neutral
        self.label_map = {0: "contradiction", 1: "entailment", 2: "neutral"}
        self.entailment_idx = 1
        self.contradiction_idx = 0
        self.neutral_idx = 2
        
        print("NLI model loaded successfully")
    
    def create_hypothesis(
        self,
        subject: str,
        predicate: str,
        obj: str,
        subject_synonyms: List[str],
        object_synonyms: List[str]
    ) -> str:
        """
        Create a hypothesis statement from the triple with synonym context.
        
        The hypothesis includes synonym information to help the model understand
        that different names refer to the same entity.
        """
        # Map predicates to natural language
        predicate_map = {
            "stimulates": "stimulates",
            "inhibits": "inhibits",
            "affects": "affects",
            "causes": "causes",
            "regulates": "regulates",
            "activates": "activates",
            "suppresses": "suppresses",
        }
        
        pred_text = predicate_map.get(predicate.lower(), predicate)
        
        # Build synonym context
        # Limit to top 5 synonyms to avoid overly long context
        subject_syns = subject_synonyms[:5] if subject_synonyms else [subject]
        object_syns = object_synonyms[:5] if object_synonyms else [obj]
        
        # Create context about equivalent names
        subject_context = ""
        if len(subject_syns) > 1:
            other_names = [s for s in subject_syns if s.lower() != subject.lower()][:3]
            if other_names:
                subject_context = f" (also known as {', '.join(other_names)})"
        
        object_context = ""
        if len(object_syns) > 1:
            other_names = [s for s in object_syns if s.lower() != obj.lower()][:3]
            if other_names:
                object_context = f" (also known as {', '.join(other_names)})"
        
        # Construct hypothesis
        hypothesis = f"{subject}{subject_context} {pred_text} {obj}{object_context}."
        
        return hypothesis
    
    def evaluate_sentence(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """
        Evaluate a single premise-hypothesis pair.
        
        Returns:
            Dict with scores for each label
        """
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
            padding=True
        )
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        
        probs = probs[0].cpu().numpy()
        
        return {
            "entailment": float(probs[self.entailment_idx]),
            "contradiction": float(probs[self.contradiction_idx]),
            "neutral": float(probs[self.neutral_idx])
        }
    
    def evaluate_abstract(
        self,
        abstract: str,
        hypothesis: str
    ) -> Dict[str, Any]:
        """
        Evaluate all sentences in an abstract against the hypothesis.
        
        Returns:
            Dict with aggregated results and per-sentence details
        """
        # Split abstract into sentences
        sentences = sent_tokenize(abstract)
        
        if not sentences:
            return {
                "prediction": False,
                "confidence": 0.0,
                "max_entailment": 0.0,
                "max_contradiction": 0.0,
                "best_sentence": None,
                "sentence_scores": []
            }
        
        sentence_scores = []
        max_entailment = 0.0
        max_contradiction = 0.0
        best_sentence = None
        best_sentence_score = 0.0
        
        for sentence in sentences:
            if len(sentence.strip()) < 10:  # Skip very short sentences
                continue
                
            scores = self.evaluate_sentence(sentence, hypothesis)
            sentence_scores.append({
                "sentence": sentence,
                "scores": scores
            })
            
            if scores["entailment"] > max_entailment:
                max_entailment = scores["entailment"]
                if scores["entailment"] > best_sentence_score:
                    best_sentence = sentence
                    best_sentence_score = scores["entailment"]
            
            if scores["contradiction"] > max_contradiction:
                max_contradiction = scores["contradiction"]
        
        # Determine prediction based on aggregation strategy
        if self.config.aggregation_strategy == "max":
            # Predict True if any sentence has high entailment
            prediction = max_entailment >= self.config.entailment_threshold
            confidence = max_entailment
            
        elif self.config.aggregation_strategy == "mean":
            # Use mean entailment score
            mean_entailment = sum(s["scores"]["entailment"] for s in sentence_scores) / len(sentence_scores)
            prediction = mean_entailment >= self.config.entailment_threshold
            confidence = mean_entailment
            
        elif self.config.aggregation_strategy == "threshold_count":
            # Count sentences above threshold
            count = sum(1 for s in sentence_scores if s["scores"]["entailment"] >= self.config.entailment_threshold)
            prediction = count >= self.config.min_supporting_sentences
            confidence = max_entailment
            
        else:
            prediction = max_entailment >= self.config.entailment_threshold
            confidence = max_entailment
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "max_entailment": max_entailment,
            "max_contradiction": max_contradiction,
            "best_sentence": best_sentence,
            "sentence_scores": sentence_scores if self.config.verbose else []
        }


# ============================================================================
# Main Evaluation Pipeline
# ============================================================================

@dataclass
class EvaluationResult:
    """Result for a single triple evaluation."""
    subject: str
    predicate: str
    obj: str
    pmid: str
    ground_truth: bool
    prediction: bool
    confidence: float
    max_entailment: float
    max_contradiction: float
    best_sentence: Optional[str]
    nli_time_seconds: float
    hypothesis: str
    abstract_available: bool
    error: Optional[str] = None


def run_evaluation(
    test_data_path: str,
    config: Config,
    output_path: Optional[str] = None,
    limit: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run the full evaluation pipeline.
    
    Args:
        test_data_path: Path to test_data.tsv
        config: Configuration object
        output_path: Optional path to save results
        limit: Optional limit on number of rows to process
        
    Returns:
        Dictionary with evaluation metrics and detailed results
    """
    print("\n" + "="*60)
    print("NLI Triple Verification Evaluation")
    print("="*60)
    
    # Load test data
    print(f"\nLoading test data from: {test_data_path}")
    df = pd.read_csv(test_data_path, sep='\t')
    print(f"Loaded {len(df)} rows")
    
    if limit:
        df = df.head(limit)
        print(f"Limited to {len(df)} rows")
    
    # Initialize components
    print("\nInitializing components...")
    synonym_resolver = SynonymResolver(config)
    abstract_fetcher = AbstractFetcher(config)
    nli_evaluator = NLIEvaluator(config)
    
    # Prefetch abstracts for all PMIDs
    print("\nPrefetching abstracts...")
    pmids = df['PMID'].astype(str).tolist()
    abstracts = abstract_fetcher.fetch_abstracts_batch(pmids)
    print(f"Fetched {len(abstracts)} abstracts")
    
    # Run evaluation
    print("\nRunning NLI evaluation...")
    results: List[EvaluationResult] = []
    nli_times = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        subject = row['subject']
        predicate = row['predicate']
        obj = row['object']
        pmid = str(row['PMID'])
        subject_curie = row.get('subject_curie', None)
        object_curie = row.get('object_curie', None)
        
        # Parse ground truth
        ground_truth_raw = row['Supported']
        if isinstance(ground_truth_raw, bool):
            ground_truth = ground_truth_raw
        else:
            ground_truth = str(ground_truth_raw).lower() == 'true'
        
        # Get abstract
        abstract_data = abstracts.get(pmid)
        if not abstract_data or not abstract_data.get('abstract'):
            results.append(EvaluationResult(
                subject=subject,
                predicate=predicate,
                obj=obj,
                pmid=pmid,
                ground_truth=ground_truth,
                prediction=False,
                confidence=0.0,
                max_entailment=0.0,
                max_contradiction=0.0,
                best_sentence=None,
                nli_time_seconds=0.0,
                hypothesis="",
                abstract_available=False,
                error="No abstract available"
            ))
            continue
        
        abstract = abstract_data['abstract']
        
        # Get synonyms (timing not included in NLI time)
        subject_synonyms = synonym_resolver.get_synonyms(subject, subject_curie)
        object_synonyms = synonym_resolver.get_synonyms(obj, object_curie)
        
        # Create hypothesis
        hypothesis = nli_evaluator.create_hypothesis(
            subject, predicate, obj, subject_synonyms, object_synonyms
        )
        
        # Run NLI evaluation (timed)
        start_time = time.time()
        nli_result = nli_evaluator.evaluate_abstract(abstract, hypothesis)
        nli_time = time.time() - start_time
        nli_times.append(nli_time)
        
        results.append(EvaluationResult(
            subject=subject,
            predicate=predicate,
            obj=obj,
            pmid=pmid,
            ground_truth=ground_truth,
            prediction=nli_result["prediction"],
            confidence=nli_result["confidence"],
            max_entailment=nli_result["max_entailment"],
            max_contradiction=nli_result["max_contradiction"],
            best_sentence=nli_result["best_sentence"],
            nli_time_seconds=nli_time,
            hypothesis=hypothesis,
            abstract_available=True
        ))
    
    # Calculate metrics
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    # Filter to only evaluable results (with abstracts)
    evaluable_results = [r for r in results if r.abstract_available]
    
    if not evaluable_results:
        print("No evaluable results (no abstracts found)")
        return {"error": "No evaluable results"}
    
    y_true = [r.ground_truth for r in evaluable_results]
    y_pred = [r.prediction for r in evaluable_results]
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"\nTotal samples: {len(results)}")
    print(f"Evaluable samples (with abstracts): {len(evaluable_results)}")
    print(f"Skipped (no abstract): {len(results) - len(evaluable_results)}")
    
    print(f"\n--- Classification Metrics ---")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 False  True")
    print(f"Actual False     {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"Actual True      {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    # Detailed classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Not Supported', 'Supported']))
    
    # Timing statistics
    print(f"\n--- NLI Timing Statistics ---")
    if nli_times:
        avg_time = sum(nli_times) / len(nli_times)
        min_time = min(nli_times)
        max_time = max(nli_times)
        total_time = sum(nli_times)
        
        print(f"Average NLI time per PMID: {avg_time:.4f} seconds")
        print(f"Min NLI time: {min_time:.4f} seconds")
        print(f"Max NLI time: {max_time:.4f} seconds")
        print(f"Total NLI time: {total_time:.2f} seconds")
        print(f"Throughput: {len(nli_times)/total_time:.2f} PMIDs/second")
    
    # Confidence analysis
    print(f"\n--- Confidence Analysis ---")
    correct = [r for r in evaluable_results if r.prediction == r.ground_truth]
    incorrect = [r for r in evaluable_results if r.prediction != r.ground_truth]
    
    if correct:
        avg_conf_correct = sum(r.confidence for r in correct) / len(correct)
        print(f"Avg confidence (correct predictions): {avg_conf_correct:.4f}")
    if incorrect:
        avg_conf_incorrect = sum(r.confidence for r in incorrect) / len(incorrect)
        print(f"Avg confidence (incorrect predictions): {avg_conf_incorrect:.4f}")
    
    # Breakdown by predicate
    print(f"\n--- Breakdown by Predicate ---")
    predicate_results = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in evaluable_results:
        predicate_results[r.predicate]["total"] += 1
        if r.prediction == r.ground_truth:
            predicate_results[r.predicate]["correct"] += 1
    
    for pred, stats in sorted(predicate_results.items()):
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"  {pred}: {acc:.2%} ({stats['correct']}/{stats['total']})")
    
    # Prepare output
    output = {
        "config": {
            "model_name": config.model_name,
            "entailment_threshold": config.entailment_threshold,
            "aggregation_strategy": config.aggregation_strategy,
            "device": config.device
        },
        "metrics": {
            "total_samples": len(results),
            "evaluable_samples": len(evaluable_results),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": cm.tolist()
        },
        "timing": {
            "avg_nli_seconds_per_pmid": sum(nli_times) / len(nli_times) if nli_times else 0,
            "total_nli_seconds": sum(nli_times),
            "throughput_pmids_per_second": len(nli_times) / sum(nli_times) if sum(nli_times) > 0 else 0
        },
        "detailed_results": [
            {
                "subject": r.subject,
                "predicate": r.predicate,
                "object": r.obj,
                "pmid": r.pmid,
                "ground_truth": r.ground_truth,
                "prediction": r.prediction,
                "confidence": r.confidence,
                "max_entailment": r.max_entailment,
                "max_contradiction": r.max_contradiction,
                "best_sentence": r.best_sentence,
                "nli_time_seconds": r.nli_time_seconds,
                "hypothesis": r.hypothesis,
                "abstract_available": r.abstract_available,
                "error": r.error
            }
            for r in results
        ]
    }
    
    # Save output if path provided
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to: {output_path}")
    
    return output


# ============================================================================
# CLI Interface
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate NLI-based triple verification against ground truth"
    )
    parser.add_argument(
        "--test_data", "-t",
        type=str,
        required=True,
        help="Path to test_data.tsv file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path to save JSON results (optional)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="pritamdeka/PubMedBERT-MNLI-MedNLI",
        help="HuggingFace model name for NLI"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Entailment threshold for positive prediction (default: 0.5)"
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        choices=["max", "mean", "threshold_count"],
        default="max",
        help="Strategy for aggregating sentence-level scores (default: max)"
    )
    parser.add_argument(
        "--email",
        type=str,
        default="your.email@example.com",
        help="Email for NCBI E-utilities (required for high-volume requests)"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="NCBI API key for higher rate limits (optional)"
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="Limit number of rows to process (for testing)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU usage even if GPU is available"
    )
    
    args = parser.parse_args()
    
    # Create config
    config = Config(
        model_name=args.model,
        entailment_threshold=args.threshold,
        aggregation_strategy=args.aggregation,
        ncbi_email=args.email,
        ncbi_api_key=args.api_key,
        verbose=args.verbose,
        device="cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    
    # Run evaluation
    run_evaluation(
        test_data_path=args.test_data,
        config=config,
        output_path=args.output,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
