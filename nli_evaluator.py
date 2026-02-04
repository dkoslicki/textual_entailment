#!/usr/bin/env python3
"""
NLI-based Triple Verification Evaluator

This script evaluates the performance of using a biomedical NLI model
to verify whether semantic triples are supported by PubMed abstracts.

Usage:
    python nli_evaluator.py --test_data path/to/test_data.tsv --output results.json

Requirements:
    pip install transformers torch pandas scikit-learn requests tqdm
"""

import argparse
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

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
    
    # Entailment thresholds
    entailment_threshold: float = 0.5  # Score above this = supported
    
    # NCBI settings
    ncbi_email: str = "nli_evaluator@example.com"
    ncbi_api_key: Optional[str] = None
    
    # API endpoints
    node_norm_url: str = "https://nodenormalization-sri.renci.org/1.4/get_normalized_nodes"
    arax_url: str = "https://arax.ncats.io/api/arax/v1.4"
    
    # Strategy for combining sentence-level results
    # Options: "max" (any sentence supports), "mean" (average), "first_match"
    aggregation_strategy: str = "max"
    
    # Whether to use sentence-level or full abstract
    use_sentence_level: bool = True


# ============================================================================
# Synonym Resolution (using public APIs)
# ============================================================================

class SynonymResolver:
    """Resolves entity names to their synonyms using Node Normalization API."""
    
    def __init__(self, config: Config):
        self.config = config
        self._cache: Dict[str, List[str]] = {}
        self.session = requests.Session()
    
    def _preprocess_name(self, name: str) -> str:
        """Clean up entity names by removing brackets and normalizing."""
        if not name:
            return name
        cleaned = re.sub(r'\s*\[.*?\]', '', name)
        cleaned = cleaned.replace(', ', ' ').replace('/', ' ')
        cleaned = ' '.join(cleaned.split())
        return cleaned
    
    def get_synonyms(self, entity_name: str, entity_curie: Optional[str] = None) -> List[str]:
        """
        Get synonyms for an entity using Node Normalization API.
        
        Returns list of synonym names including the original name.
        """
        cache_key = f"{entity_curie}|{entity_name}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        synonyms = set()
        cleaned_name = self._preprocess_name(entity_name)
        synonyms.add(cleaned_name.lower())
        synonyms.add(entity_name.lower())
        
        # Try to get CURIE from ARAX if not provided
        curie = entity_curie
        if not curie and cleaned_name:
            curie = self._name_to_curie(cleaned_name)
        
        # Query Node Normalization API
        if curie:
            try:
                nn_synonyms = self._get_node_norm_synonyms(curie)
                synonyms.update(s.lower() for s in nn_synonyms)
            except Exception as e:
                pass  # Silently continue if API fails
        
        result = list(synonyms)
        self._cache[cache_key] = result
        return result
    
    def _get_node_norm_synonyms(self, curie: str) -> List[str]:
        """Query Node Normalization API for synonyms."""
        try:
            response = self.session.get(
                self.config.node_norm_url,
                params={'curie': curie, 'conflate': 'true'},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                if curie in data and data[curie]:
                    node_data = data[curie]
                    synonyms = []
                    if "id" in node_data and "label" in node_data["id"]:
                        synonyms.append(node_data["id"]["label"])
                    if "equivalent_identifiers" in node_data:
                        for eq_id in node_data["equivalent_identifiers"]:
                            if "label" in eq_id and eq_id["label"]:
                                synonyms.append(eq_id["label"])
                    return synonyms
        except Exception:
            pass
        return []
    
    def _name_to_curie(self, name: str) -> Optional[str]:
        """Convert a name to a CURIE using ARAX entity lookup."""
        try:
            response = self.session.get(
                f"{self.config.arax_url}/entity",
                params={'q': name},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                if name in data and data[name]:
                    return data[name].get('id', {}).get('identifier')
        except Exception:
            pass
        return None
    
    def format_synonym_context(self, entity_name: str, synonyms: List[str]) -> str:
        """Format synonyms as context string for the NLI model."""
        if not synonyms or len(synonyms) <= 1:
            return ""
        
        # Remove duplicates and the original name
        unique_synonyms = [s for s in synonyms if s.lower() != entity_name.lower()][:5]
        if not unique_synonyms:
            return ""
        
        return f"{entity_name} is also known as: {', '.join(unique_synonyms)}."


# ============================================================================
# Abstract Fetcher
# ============================================================================

class AbstractFetcher:
    """Fetches PubMed abstracts using NCBI E-utilities."""
    
    def __init__(self, config: Config):
        self.config = config
        self.session = requests.Session()
        self._cache: Dict[str, dict] = {}
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    def fetch_abstract(self, pmid: str) -> Optional[dict]:
        """
        Fetch abstract text for a given PMID.
        
        Returns dict with 'title' and 'abstract' keys, or None if not found.
        """
        # Clean PMID
        pmid = str(pmid).replace("PMID:", "").strip()
        
        if pmid in self._cache:
            return self._cache[pmid]
        
        try:
            params = {
                'db': 'pubmed',
                'id': pmid,
                'rettype': 'xml',
                'retmode': 'xml',
                'email': self.config.ncbi_email
            }
            if self.config.ncbi_api_key:
                params['api_key'] = self.config.ncbi_api_key
            
            response = self.session.get(
                f"{self.base_url}/efetch.fcgi",
                params=params,
                timeout=30
            )
            
            if response.status_code == 200:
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
                
                abstract = ' '.join(abstract_parts)
                
                result = {'title': title, 'abstract': abstract, 'pmid': pmid}
                self._cache[pmid] = result
                return result
                
        except Exception as e:
            print(f"Error fetching PMID {pmid}: {e}")
        
        return None


# ============================================================================
# NLI Model
# ============================================================================

class NLIModel:
    """Biomedical NLI model for triple verification."""
    
    def __init__(self, config: Config):
        self.config = config
        print(f"Loading NLI model: {config.model_name} on {config.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=3
        )
        self.model.to(config.device)
        self.model.eval()
        
        # Label mapping (check model config)
        # For PubMedBERT-MNLI-MedNLI: 0=contradiction, 1=entailment, 2=neutral
        self.label_map = {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
    
    def predict(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """
        Predict NLI labels for a premise-hypothesis pair.
        
        Returns dict with scores for each label.
        """
        inputs = self.tokenizer(
            premise, hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
            padding=True
        )
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
        
        return {
            'contradiction': probs[0].item(),
            'entailment': probs[1].item(),
            'neutral': probs[2].item()
        }
    
    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, float]]:
        """Predict NLI labels for multiple premise-hypothesis pairs."""
        if not pairs:
            return []
        
        premises = [p[0] for p in pairs]
        hypotheses = [p[1] for p in pairs]
        
        inputs = self.tokenizer(
            premises, hypotheses,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
            padding=True
        )
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        
        results = []
        for i in range(len(pairs)):
            results.append({
                'contradiction': probs[i][0].item(),
                'entailment': probs[i][1].item(),
                'neutral': probs[i][2].item()
            })
        
        return results


# ============================================================================
# Triple Verifier
# ============================================================================

class TripleVerifier:
    """Verifies semantic triples against PubMed abstracts using NLI."""
    
    # Predicate mappings for generating natural language hypotheses
    PREDICATE_TEMPLATES = {
        'stimulates': [
            "{subject} stimulates {object}",
            "{subject} activates {object}",
            "{subject} increases {object}",
            "{subject} upregulates {object}",
            "{subject} promotes {object}",
        ],
        'inhibits': [
            "{subject} inhibits {object}",
            "{subject} suppresses {object}",
            "{subject} decreases {object}",
            "{subject} downregulates {object}",
            "{subject} blocks {object}",
        ],
        'affects': [
            "{subject} affects {object}",
            "{subject} regulates {object}",
            "{subject} modulates {object}",
        ],
    }
    
    def __init__(self, config: Config):
        self.config = config
        self.nli_model = NLIModel(config)
        self.synonym_resolver = SynonymResolver(config)
        self.abstract_fetcher = AbstractFetcher(config)
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 20]
    
    def _generate_hypothesis(self, subject: str, predicate: str, obj: str) -> str:
        """Generate a natural language hypothesis from a triple."""
        predicate_lower = predicate.lower()
        
        # Use first template for the predicate
        if predicate_lower in self.PREDICATE_TEMPLATES:
            template = self.PREDICATE_TEMPLATES[predicate_lower][0]
        else:
            template = "{subject} " + predicate_lower + " {object}"
        
        return template.format(subject=subject, object=obj)
    
    def _build_premise_with_context(
        self, 
        text: str, 
        subject_synonyms: List[str], 
        object_synonyms: List[str],
        subject_name: str,
        object_name: str
    ) -> str:
        """Build premise with synonym context prepended."""
        context_parts = []
        
        # Add subject synonym context
        subj_context = self.synonym_resolver.format_synonym_context(subject_name, subject_synonyms)
        if subj_context:
            context_parts.append(subj_context)
        
        # Add object synonym context
        obj_context = self.synonym_resolver.format_synonym_context(object_name, object_synonyms)
        if obj_context:
            context_parts.append(obj_context)
        
        if context_parts:
            context = " ".join(context_parts) + " "
            return context + text
        
        return text
    
    def verify_triple(
        self,
        subject: str,
        predicate: str,
        obj: str,
        pmid: str,
        subject_curie: Optional[str] = None,
        object_curie: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Verify if a triple is supported by the abstract for a given PMID.
        
        Returns dict with:
            - is_supported: bool
            - entailment_score: float
            - contradiction_score: float
            - neutral_score: float
            - nli_time_seconds: float (time for NLI inference only)
            - details: dict with additional info
        """
        result = {
            'is_supported': False,
            'entailment_score': 0.0,
            'contradiction_score': 0.0,
            'neutral_score': 0.0,
            'nli_time_seconds': 0.0,
            'details': {}
        }
        
        # Get synonyms (not timed - this is preprocessing)
        subject_synonyms = self.synonym_resolver.get_synonyms(subject, subject_curie)
        object_synonyms = self.synonym_resolver.get_synonyms(obj, object_curie)
        
        # Fetch abstract (not timed)
        abstract_data = self.abstract_fetcher.fetch_abstract(pmid)
        if not abstract_data or not abstract_data.get('abstract'):
            result['details']['error'] = 'No abstract available'
            return result
        
        abstract = abstract_data['abstract']
        title = abstract_data.get('title', '')
        
        # Generate hypothesis
        hypothesis = self._generate_hypothesis(subject, predicate, obj)
        
        # Build premise(s)
        if self.config.use_sentence_level:
            # Split into sentences and evaluate each
            full_text = f"{title}. {abstract}" if title else abstract
            sentences = self._split_into_sentences(full_text)
            
            if not sentences:
                sentences = [abstract]
            
            # Build premises with context
            premises = [
                self._build_premise_with_context(
                    sent, subject_synonyms, object_synonyms, subject, obj
                )
                for sent in sentences
            ]
            
            # Time only the NLI inference
            start_time = time.time()
            
            # Predict for all sentences
            pairs = [(p, hypothesis) for p in premises]
            predictions = self.nli_model.predict_batch(pairs)
            
            nli_time = time.time() - start_time
            
            # Aggregate results
            if self.config.aggregation_strategy == "max":
                # Take max entailment score
                best_idx = max(range(len(predictions)), 
                              key=lambda i: predictions[i]['entailment'])
                best_pred = predictions[best_idx]
                result['entailment_score'] = best_pred['entailment']
                result['contradiction_score'] = best_pred['contradiction']
                result['neutral_score'] = best_pred['neutral']
                result['details']['best_sentence'] = sentences[best_idx] if best_idx < len(sentences) else ""
            
            elif self.config.aggregation_strategy == "mean":
                result['entailment_score'] = sum(p['entailment'] for p in predictions) / len(predictions)
                result['contradiction_score'] = sum(p['contradiction'] for p in predictions) / len(predictions)
                result['neutral_score'] = sum(p['neutral'] for p in predictions) / len(predictions)
            
            result['details']['num_sentences'] = len(sentences)
            
        else:
            # Use full abstract as single premise
            premise = self._build_premise_with_context(
                abstract, subject_synonyms, object_synonyms, subject, obj
            )
            
            start_time = time.time()
            prediction = self.nli_model.predict(premise, hypothesis)
            nli_time = time.time() - start_time
            
            result['entailment_score'] = prediction['entailment']
            result['contradiction_score'] = prediction['contradiction']
            result['neutral_score'] = prediction['neutral']
        
        result['nli_time_seconds'] = nli_time
        result['is_supported'] = result['entailment_score'] >= self.config.entailment_threshold
        result['details']['hypothesis'] = hypothesis
        result['details']['subject_synonyms'] = subject_synonyms[:5]
        result['details']['object_synonyms'] = object_synonyms[:5]
        
        return result


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_test_data(
    test_file: str,
    config: Config,
    output_file: Optional[str] = None,
    max_samples: Optional[int] = None
) -> Dict[str, Any]:
    """
    Evaluate NLI model on test data.
    
    Args:
        test_file: Path to TSV file with test data
        config: Configuration object
        output_file: Optional path to save detailed results
        max_samples: Optional limit on number of samples to evaluate
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Load test data
    print(f"Loading test data from {test_file}")
    df = pd.read_csv(test_file, sep='\t')
    
    if max_samples:
        df = df.head(max_samples)
    
    print(f"Evaluating {len(df)} samples")
    print(f"Using device: {config.device}")
    print(f"Entailment threshold: {config.entailment_threshold}")
    print(f"Aggregation strategy: {config.aggregation_strategy}")
    print(f"Sentence-level: {config.use_sentence_level}")
    print("-" * 60)
    
    # Initialize verifier
    verifier = TripleVerifier(config)
    
    # Collect results
    predictions = []
    ground_truth = []
    nli_times = []
    detailed_results = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        subject = row['subject']
        predicate = row['predicate']
        obj = row['object']
        pmid = str(row['PMID'])
        subject_curie = row.get('subject_curie')
        object_curie = row.get('object_curie')
        
        # Parse ground truth
        gt_str = str(row['Supported']).lower().strip()
        gt = gt_str == 'true'
        
        # Verify triple
        result = verifier.verify_triple(
            subject=subject,
            predicate=predicate,
            obj=obj,
            pmid=pmid,
            subject_curie=subject_curie if pd.notna(subject_curie) else None,
            object_curie=object_curie if pd.notna(object_curie) else None
        )
        
        predictions.append(result['is_supported'])
        ground_truth.append(gt)
        nli_times.append(result['nli_time_seconds'])
        
        # Store detailed result
        detailed_results.append({
            'row_index': idx,
            'subject': subject,
            'predicate': predicate,
            'object': obj,
            'pmid': pmid,
            'ground_truth': gt,
            'predicted': result['is_supported'],
            'correct': result['is_supported'] == gt,
            'entailment_score': result['entailment_score'],
            'contradiction_score': result['contradiction_score'],
            'neutral_score': result['neutral_score'],
            'nli_time_seconds': result['nli_time_seconds'],
            **result['details']
        })
        
        # Add small delay to avoid rate limiting on NCBI
        time.sleep(0.1)
    
    # Calculate metrics
    accuracy = accuracy_score(ground_truth, predictions)
    precision = precision_score(ground_truth, predictions, zero_division=0)
    recall = recall_score(ground_truth, predictions, zero_division=0)
    f1 = f1_score(ground_truth, predictions, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(ground_truth, predictions)
    
    # Classification report
    class_report = classification_report(
        ground_truth, predictions, 
        target_names=['Not Supported', 'Supported'],
        output_dict=True
    )
    
    # Timing stats
    avg_nli_time = sum(nli_times) / len(nli_times) if nli_times else 0
    total_nli_time = sum(nli_times)
    
    # Compile results
    results = {
        'config': {
            'model_name': config.model_name,
            'entailment_threshold': config.entailment_threshold,
            'aggregation_strategy': config.aggregation_strategy,
            'use_sentence_level': config.use_sentence_level,
            'device': config.device,
        },
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'total_samples': len(predictions),
            'correct_predictions': sum(1 for p, g in zip(predictions, ground_truth) if p == g),
        },
        'timing': {
            'avg_nli_time_per_sample_seconds': avg_nli_time,
            'total_nli_time_seconds': total_nli_time,
            'samples_per_second': len(predictions) / total_nli_time if total_nli_time > 0 else 0,
        },
        'confusion_matrix': {
            'true_negatives': int(cm[0][0]),
            'false_positives': int(cm[0][1]),
            'false_negatives': int(cm[1][0]),
            'true_positives': int(cm[1][1]),
        },
        'classification_report': class_report,
        'detailed_results': detailed_results,
    }
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nMetrics:")
    print(f"  Accuracy:  {accuracy:.4f} ({results['metrics']['correct_predictions']}/{results['metrics']['total_samples']})")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0][0]:4d}  FP: {cm[0][1]:4d}")
    print(f"  FN: {cm[1][0]:4d}  TP: {cm[1][1]:4d}")
    print(f"\nTiming (NLI inference only):")
    print(f"  Average time per sample: {avg_nli_time*1000:.2f} ms")
    print(f"  Total NLI time: {total_nli_time:.2f} seconds")
    print(f"  Throughput: {results['timing']['samples_per_second']:.2f} samples/second")
    print("=" * 60)
    
    # Save detailed results
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nDetailed results saved to: {output_file}")
    
    return results


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate NLI model for triple verification"
    )
    parser.add_argument(
        "--test_data", 
        type=str, 
        default="/mnt/user-data/uploads/test_data.tsv",
        help="Path to test data TSV file"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="nli_evaluation_results.json",
        help="Path to save detailed results"
    )
    parser.add_argument(
        "--max_samples", 
        type=int, 
        default=None,
        help="Maximum number of samples to evaluate (for testing)"
    )
    parser.add_argument(
        "--threshold", 
        type=float, 
        default=0.5,
        help="Entailment score threshold for classification"
    )
    parser.add_argument(
        "--aggregation", 
        type=str, 
        default="max",
        choices=["max", "mean"],
        help="Aggregation strategy for sentence-level predictions"
    )
    parser.add_argument(
        "--full_abstract", 
        action="store_true",
        help="Use full abstract instead of sentence-level evaluation"
    )
    parser.add_argument(
        "--ncbi_email",
        type=str,
        default="nli_evaluator@example.com",
        help="Email for NCBI E-utilities"
    )
    parser.add_argument(
        "--ncbi_api_key",
        type=str,
        default=None,
        help="NCBI API key for higher rate limits"
    )
    
    args = parser.parse_args()
    
    # Create config
    config = Config(
        entailment_threshold=args.threshold,
        aggregation_strategy=args.aggregation,
        use_sentence_level=not args.full_abstract,
        ncbi_email=args.ncbi_email,
        ncbi_api_key=args.ncbi_api_key,
    )
    
    # Run evaluation
    results = evaluate_test_data(
        test_file=args.test_data,
        config=config,
        output_file=args.output,
        max_samples=args.max_samples
    )
    
    return results


if __name__ == "__main__":
    main()
