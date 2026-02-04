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
    
    # Translator Name Lookup API for synonym resolution
    name_lookup_url: str = "https://name-lookup.transltr.io/lookup"
    
    # Strategy for combining sentence-level results
    # Options: "max" (any sentence supports), "mean", "threshold_count"
    aggregation_strategy: str = "max"
    
    # For threshold_count strategy: minimum sentences needed
    min_supporting_sentences: int = 1
    
    # Entity verification settings
    require_both_entities: bool = True  # If True, predict False if both entities not found
    entity_not_found_penalty: float = 0.5  # Multiply confidence by this if entity missing
    
    # Verbose output
    verbose: bool = False


# ============================================================================
# Helper Functions
# ============================================================================

def clean_entity_name(name: str) -> str:
    """Remove bracketed annotations and clean up entity names."""
    if not name:
        return name
    # Remove [Chemical/Ingredient], [EPC], etc.
    cleaned = re.sub(r'\s*\[.*?\]', '', name)
    # Remove trailing/leading whitespace and normalize
    cleaned = ' '.join(cleaned.split())
    return cleaned


# ============================================================================
# Synonym Resolution (using Translator Name Lookup API)
# ============================================================================

class SynonymResolver:
    """
    Resolves entity names to their synonyms using Translator Name Lookup API.
    
    Primary API: https://name-lookup.transltr.io/lookup
    
    Strategy:
    - Fetch ALL synonyms from the API for broad sentence matching
    - Filter to matched synonyms for hypothesis construction
    - Cache results aggressively to avoid repeated API calls
    """
    
    def __init__(self, config: Config):
        self.config = config
        self._cache: Dict[str, Dict[str, Any]] = {}  # entity -> {synonyms, curie, label, score}
        self.session = requests.Session()
        self.name_lookup_url = "https://name-lookup.transltr.io/lookup"
    
    def get_synonyms(self, entity_name: str, entity_curie: Optional[str] = None) -> List[str]:
        """
        Get all synonyms for an entity using Translator Name Lookup API.
        
        Args:
            entity_name: The primary name of the entity
            entity_curie: Optional CURIE (used for cache key, not lookup)
            
        Returns:
            List of all synonym names (lowercase, deduplicated)
        """
        # Clean entity name first
        cleaned_name = clean_entity_name(entity_name)
        cache_key = f"{entity_curie}:{cleaned_name}" if entity_curie else cleaned_name
        
        if cache_key in self._cache:
            return self._cache[cache_key]["synonyms"]
        
        # Query the Name Lookup API
        synonyms = set()
        synonyms.add(entity_name.lower())
        synonyms.add(cleaned_name.lower())
        
        try:
            result = self._query_name_lookup(cleaned_name)
            if result:
                # Add all synonyms from the best match
                for syn in result.get("synonyms", []):
                    synonyms.add(syn.lower())
                
                # Also add the label
                if result.get("label"):
                    synonyms.add(result["label"].lower())
                
                # Store full result in cache
                self._cache[cache_key] = {
                    "synonyms": list(synonyms),
                    "curie": result.get("curie"),
                    "label": result.get("label"),
                    "score": result.get("score", 0),
                    "types": result.get("types", [])
                }
            else:
                # No result from API - use heuristic abbreviations as fallback
                heuristic_abbrevs = self._extract_heuristic_abbreviations(cleaned_name)
                synonyms.update(heuristic_abbrevs)
                
                self._cache[cache_key] = {
                    "synonyms": list(synonyms),
                    "curie": None,
                    "label": cleaned_name,
                    "score": 0,
                    "types": []
                }
        except Exception as e:
            if self.config.verbose:
                print(f"  Warning: Name Lookup API failed for '{cleaned_name}': {e}")
            
            # Fallback to heuristics
            heuristic_abbrevs = self._extract_heuristic_abbreviations(cleaned_name)
            synonyms.update(heuristic_abbrevs)
            
            self._cache[cache_key] = {
                "synonyms": list(synonyms),
                "curie": None,
                "label": cleaned_name,
                "score": 0,
                "types": []
            }
        
        # Sort by length (shorter = abbreviations, good for matching)
        result_synonyms = sorted(list(synonyms), key=len)
        self._cache[cache_key]["synonyms"] = result_synonyms
        
        if self.config.verbose:
            print(f"  Synonyms for '{cleaned_name}': {len(result_synonyms)} found")
            if len(result_synonyms) <= 10:
                print(f"    {result_synonyms}")
            else:
                print(f"    {result_synonyms[:5]}...{result_synonyms[-3:]}")
        
        return result_synonyms
    
    def get_matched_synonyms(
        self, 
        entity_name: str, 
        text: str, 
        entity_curie: Optional[str] = None
    ) -> List[str]:
        """
        Get only the synonyms that actually appear in the given text.
        
        This is useful for hypothesis construction - we only want to include
        synonyms that are relevant to the specific text being evaluated.
        
        Args:
            entity_name: The primary name of the entity
            text: The text to search for matches
            entity_curie: Optional CURIE
            
        Returns:
            List of synonyms that appear in the text (case-insensitive)
        """
        all_synonyms = self.get_synonyms(entity_name, entity_curie)
        text_lower = text.lower()
        
        matched = []
        for syn in all_synonyms:
            syn_lower = syn.lower()
            if len(syn_lower) < 2:
                continue
            
            # For short synonyms (likely abbreviations), require word boundaries
            if len(syn_lower) <= 4:
                # Check if it appears as a word or within a hyphenated term
                pattern = r'\b' + re.escape(syn_lower) + r'\b'
                if re.search(pattern, text_lower):
                    matched.append(syn)
                else:
                    # Also check hyphenated compounds (e.g., "AURKC-GFP")
                    parts = re.findall(r'[a-zA-Z0-9]+', text_lower)
                    if syn_lower in parts:
                        matched.append(syn)
            else:
                # For longer synonyms, simple substring match
                if syn_lower in text_lower:
                    matched.append(syn)
        
        return matched
    
    def _query_name_lookup(self, name: str, limit: int = 5) -> Optional[Dict[str, Any]]:
        """
        Query the Translator Name Lookup API.
        
        Args:
            name: Entity name to look up
            limit: Maximum number of results to return
            
        Returns:
            Best matching result dict or None
        """
        try:
            params = {
                "string": name,
                "autocomplete": "false",
                "limit": limit
            }
            
            response = self.session.get(
                self.name_lookup_url,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            results = response.json()
            
            if not results:
                return None
            
            # Return the highest-scoring result
            # The API already returns results sorted by score (descending)
            best_result = results[0]
            
            # Merge synonyms from top N results if they have similar scores
            # This helps when the entity might match multiple ontology entries
            if len(results) > 1:
                top_score = best_result.get("score", 0)
                merged_synonyms = set(best_result.get("synonyms", []))
                
                for result in results[1:limit]:
                    result_score = result.get("score", 0)
                    # If within 50% of top score, merge synonyms
                    if result_score >= top_score * 0.5:
                        merged_synonyms.update(result.get("synonyms", []))
                
                best_result["synonyms"] = list(merged_synonyms)
            
            return best_result
            
        except requests.exceptions.Timeout:
            if self.config.verbose:
                print(f"  Warning: Name Lookup API timeout for '{name}'")
            return None
        except Exception as e:
            if self.config.verbose:
                print(f"  Warning: Name Lookup API error for '{name}': {e}")
            return None
    
    def _extract_heuristic_abbreviations(self, name: str) -> List[str]:
        """
        Extract potential abbreviations using heuristics when API fails.
        
        This is a fallback for when the Name Lookup API doesn't return results.
        """
        abbrevs = []
        name_lower = name.lower()
        
        # 1. First letter of each word (common acronym pattern)
        words = re.findall(r'[a-zA-Z]+', name)
        if len(words) >= 2:
            acronym = ''.join(w[0] for w in words).lower()
            if len(acronym) >= 2:
                abbrevs.append(acronym)
        
        # 2. Handle "X kinase Y" -> "XKY" patterns
        kinase_match = re.match(r'(.+?)\s*kinase\s*([a-zA-Z0-9])?', name_lower)
        if kinase_match:
            prefix = kinase_match.group(1).strip()
            suffix = kinase_match.group(2) or ''
            prefix_words = prefix.split()
            prefix_abbrev = ''.join(w[0] for w in prefix_words if w).upper()
            if suffix:
                abbrevs.append(f"{prefix_abbrev.lower()}{suffix}")
                abbrevs.append(f"{prefix_abbrev.lower()}k{suffix}")
        
        # 3. Handle "receptor superfamily, member X" -> "drX" patterns
        member_match = re.search(r'member\s+(\d+[a-zA-Z]*)', name_lower)
        if member_match:
            member_id = member_match.group(1)
            if 'death' in name_lower or 'tnfrsf' in name_lower:
                abbrevs.append(f"dr{member_id}")
            if 'receptor' in name_lower:
                abbrevs.append(f"r{member_id}")
        
        # 4. Handle toll-like receptors
        tlr_match = re.search(r'toll[- ]?like receptor\s*(\d+)', name_lower)
        if tlr_match:
            abbrevs.append(f"tlr{tlr_match.group(1)}")
        
        # 5. Extract content from parentheses (often abbreviations)
        paren_match = re.search(r'\(([A-Z0-9-]+)\)', name)
        if paren_match:
            abbrevs.append(paren_match.group(1).lower())
        
        return abbrevs
    
    def get_entity_info(self, entity_name: str, entity_curie: Optional[str] = None) -> Dict[str, Any]:
        """
        Get full entity information including synonyms, types, and score.
        
        Useful for debugging and analysis.
        """
        cleaned_name = clean_entity_name(entity_name)
        cache_key = f"{entity_curie}:{cleaned_name}" if entity_curie else cleaned_name
        
        if cache_key not in self._cache:
            # Trigger cache population
            self.get_synonyms(entity_name, entity_curie)
        
        return self._cache.get(cache_key, {})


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
        subject_matched_synonyms: List[str],
        object_matched_synonyms: List[str]
    ) -> str:
        """
        Create a clean hypothesis statement from the triple.
        
        The hypothesis is constructed to be natural language that the NLI model
        can evaluate against the premise (abstract sentence).
        
        Uses MATCHED synonyms (synonyms that actually appear in the text being evaluated)
        to provide contextual equivalences to the NLI model.
        
        Args:
            subject: Subject entity name
            predicate: Predicate/relationship
            obj: Object entity name  
            subject_matched_synonyms: Synonyms that were found in the abstract text
            object_matched_synonyms: Synonyms that were found in the abstract text
        """
        # Clean entity names (remove [Chemical/Ingredient] etc.)
        clean_subject = clean_entity_name(subject)
        clean_object = clean_entity_name(obj)
        
        # Map predicates to natural language
        predicate_map = {
            "stimulates": "stimulates",
            "inhibits": "inhibits",
            "affects": "affects",
            "causes": "causes",
            "regulates": "regulates",
            "activates": "activates",
            "suppresses": "suppresses",
            "increases": "increases",
            "decreases": "decreases",
            "upregulates": "upregulates",
            "downregulates": "downregulates",
        }
        
        pred_text = predicate_map.get(predicate.lower(), predicate)
        
        # Use matched synonyms for context (prioritize short ones = abbreviations)
        # Only include synonyms that differ from the clean name
        subject_abbrevs = [
            s for s in sorted(subject_matched_synonyms, key=len) 
            if len(s) <= 10 and s.lower() != clean_subject.lower()
        ][:3]
        
        object_abbrevs = [
            s for s in sorted(object_matched_synonyms, key=len)
            if len(s) <= 10 and s.lower() != clean_object.lower()
        ][:3]
        
        # Build hypothesis with matched synonym context
        if subject_abbrevs:
            subject_part = f"{clean_subject} ({'/'.join(subject_abbrevs)})"
        else:
            subject_part = clean_subject
        
        if object_abbrevs:
            object_part = f"{clean_object} ({'/'.join(object_abbrevs)})"
        else:
            object_part = clean_object
        
        hypothesis = f"{subject_part} {pred_text} {object_part}."
        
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
    
    def _check_entity_in_text(self, text: str, synonyms: List[str]) -> Tuple[bool, Optional[str]]:
        """
        Check if any synonym appears in the text.
        
        Returns:
            Tuple of (found: bool, matched_term: Optional[str])
        """
        text_lower = text.lower()
        
        for syn in synonyms:
            syn_lower = syn.lower()
            
            # Skip very short synonyms unless they're likely abbreviations (all caps in original)
            if len(syn_lower) < 3:
                continue
            
            # Direct substring match
            if syn_lower in text_lower:
                return True, syn
            
            # For short potential abbreviations (2-5 chars), check for word boundaries
            # or presence within hyphenated compound terms
            if len(syn_lower) <= 5:
                # Check for word boundary match
                pattern = r'\b' + re.escape(syn_lower) + r'\b'
                if re.search(pattern, text_lower):
                    return True, syn
                
                # Check for presence in hyphenated terms (e.g., "AURKC-GFP" contains "GFP")
                # Split on hyphens and check each part
                hyphenated_parts = re.findall(r'[a-zA-Z0-9]+', text_lower)
                if syn_lower in hyphenated_parts:
                    return True, syn
        
        return False, None
    
    def _filter_relevant_sentences(
        self,
        sentences: List[str],
        subject_synonyms: List[str],
        object_synonyms: List[str]
    ) -> List[Tuple[str, bool, bool, Optional[str], Optional[str]]]:
        """
        Filter sentences to those mentioning at least one entity.
        
        Returns:
            List of tuples: (sentence, has_subject, has_object, matched_subject, matched_object)
        """
        relevant = []
        for sent in sentences:
            if len(sent.strip()) < 10:  # Skip very short sentences
                continue
            has_subject, matched_subj = self._check_entity_in_text(sent, subject_synonyms)
            has_object, matched_obj = self._check_entity_in_text(sent, object_synonyms)
            if has_subject or has_object:
                relevant.append((sent, has_subject, has_object, matched_subj, matched_obj))
        return relevant
    
    def _create_combined_premises(
        self,
        sentences_with_entities: List[Tuple[str, bool, bool, Optional[str], Optional[str]]],
        max_combinations: int = 10
    ) -> List[Tuple[str, str]]:
        """
        Create combined premises from sentences mentioning different entities.
        
        Strategy:
        1. If any sentence has BOTH entities, use those directly (highest priority)
        2. Otherwise, combine sentences: one with subject + one with object
        3. Also create a "mega-premise" with all relevant sentences combined
        
        Args:
            sentences_with_entities: List of (sentence, has_subject, has_object, matched_subj, matched_obj)
            max_combinations: Maximum number of pairwise combinations to create
            
        Returns:
            List of (combined_premise, combination_type) tuples
        """
        combined_premises = []
        
        # Separate sentences by which entity they mention
        both_entities = [(s, hs, ho, ms, mo) for s, hs, ho, ms, mo in sentences_with_entities if hs and ho]
        subject_only = [(s, hs, ho, ms, mo) for s, hs, ho, ms, mo in sentences_with_entities if hs and not ho]
        object_only = [(s, hs, ho, ms, mo) for s, hs, ho, ms, mo in sentences_with_entities if ho and not hs]
        
        # Priority 1: Sentences mentioning BOTH entities (evaluate individually)
        for sent, _, _, _, _ in both_entities:
            combined_premises.append((sent, "both_entities"))
        
        # Priority 2: Pairwise combinations of subject + object sentences
        # These are likely to contain the relationship described across two sentences
        if subject_only and object_only:
            combinations_added = 0
            for subj_sent, _, _, _, _ in subject_only:
                for obj_sent, _, _, _, _ in object_only:
                    if combinations_added >= max_combinations:
                        break
                    # Combine in order they might appear (subject action -> object effect)
                    combined = f"{subj_sent} {obj_sent}"
                    combined_premises.append((combined, "subject+object"))
                    combinations_added += 1
                if combinations_added >= max_combinations:
                    break
        
        # Priority 3: "Mega-premise" - all subject sentences + all object sentences
        # This captures context that might be spread across multiple sentences
        if subject_only or object_only:
            all_subject_text = " ".join(s for s, _, _, _, _ in subject_only)
            all_object_text = " ".join(s for s, _, _, _, _ in object_only)
            
            if all_subject_text and all_object_text:
                mega_premise = f"{all_subject_text} {all_object_text}"
                # Truncate if too long (keep under ~400 words to leave room for hypothesis)
                words = mega_premise.split()
                if len(words) > 400:
                    mega_premise = " ".join(words[:400])
                combined_premises.append((mega_premise, "mega_premise"))
            elif all_subject_text:
                combined_premises.append((all_subject_text, "subject_only"))
            elif all_object_text:
                combined_premises.append((all_object_text, "object_only"))
        
        # Priority 4: If no combinations possible, use individual sentences
        if not combined_premises:
            for sent, has_s, has_o, _, _ in sentences_with_entities:
                premise_type = "subject_mention" if has_s else "object_mention"
                combined_premises.append((sent, premise_type))
        
        return combined_premises
    
    def evaluate_abstract(
        self,
        abstract: str,
        hypothesis: str,
        subject_synonyms: List[str],
        object_synonyms: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate an abstract against the hypothesis using entity-aware sentence combination.
        
        Key improvements:
        1. Filters to sentences mentioning at least one entity
        2. Creates combined premises from sentences mentioning different entities
        3. **Entity verification**: If both entities aren't found, applies penalty/rejection
        4. Handles contradiction evidence for opposite assertions
        
        Args:
            abstract: The abstract text to evaluate
            hypothesis: The hypothesis statement (from triple)
            subject_synonyms: List of known synonyms for the subject entity
            object_synonyms: List of known synonyms for the object entity
        
        Returns:
            Dict with prediction, confidence, evidence type, and diagnostics
        """
        # Split abstract into sentences
        sentences = sent_tokenize(abstract)
        
        if not sentences:
            return self._empty_result("no_sentences")
        
        # Step 1: Filter to sentences mentioning at least one entity
        sentences_with_entities = self._filter_relevant_sentences(
            sentences, subject_synonyms, object_synonyms
        )
        
        # Track statistics (using 5-element tuple format)
        sentences_with_both = sum(1 for _, has_s, has_o, _, _ in sentences_with_entities if has_s and has_o)
        sentences_with_subject = sum(1 for _, has_s, _, _, _ in sentences_with_entities if has_s)
        sentences_with_object = sum(1 for _, _, has_o, _, _ in sentences_with_entities if has_o)
        
        # Check if entities were found at all
        subject_found = sentences_with_subject > 0
        object_found = sentences_with_object > 0
        both_found = subject_found and object_found
        
        # Fallback: if no entity mentions found, evaluate all sentences
        if not sentences_with_entities:
            if self.config.verbose:
                print(f"  Warning: No sentences mention subject or object. Evaluating all {len(sentences)} sentences.")
            sentences_with_entities = [(s, False, False, None, None) for s in sentences if len(s.strip()) >= 10]
        
        if not sentences_with_entities:
            return self._empty_result("no_valid_sentences")
        
        # Step 2: Create combined premises
        combined_premises = self._create_combined_premises(sentences_with_entities)
        
        # Step 3: Evaluate each combined premise
        premise_results = []
        
        for premise, premise_type in combined_premises:
            scores = self.evaluate_sentence(premise, hypothesis)
            premise_results.append({
                "premise": premise,
                "premise_type": premise_type,
                "scores": scores
            })
        
        if not premise_results:
            return self._empty_result("no_premises")
        
        # Step 4: Find best results
        max_entailment = max(r["scores"]["entailment"] for r in premise_results)
        max_contradiction = max(r["scores"]["contradiction"] for r in premise_results)
        
        # Find the premise with max entailment
        best_result = max(premise_results, key=lambda x: x["scores"]["entailment"])
        best_sentence = best_result["premise"]
        best_premise_type = best_result["premise_type"]
        
        # Step 5: Apply entity verification penalty
        confidence = max_entailment
        entity_penalty_applied = False
        
        if self.config.require_both_entities and not both_found:
            # Strong penalty: if both entities aren't found, less likely to be supported
            confidence = confidence * self.config.entity_not_found_penalty
            entity_penalty_applied = True
            if self.config.verbose:
                found_str = f"subject={'yes' if subject_found else 'NO'}, object={'yes' if object_found else 'NO'}"
                print(f"  Entity penalty applied ({found_str}): {max_entailment:.3f} -> {confidence:.3f}")
        
        # Step 6: Determine prediction based on aggregation strategy
        if self.config.aggregation_strategy == "max":
            prediction = confidence >= self.config.entailment_threshold
            
        elif self.config.aggregation_strategy == "mean":
            mean_entailment = sum(r["scores"]["entailment"] for r in premise_results) / len(premise_results)
            if entity_penalty_applied:
                mean_entailment *= self.config.entity_not_found_penalty
            prediction = mean_entailment >= self.config.entailment_threshold
            confidence = mean_entailment
            
        elif self.config.aggregation_strategy == "threshold_count":
            count = sum(1 for r in premise_results if r["scores"]["entailment"] >= self.config.entailment_threshold)
            prediction = count >= self.config.min_supporting_sentences
            if entity_penalty_applied and not both_found:
                prediction = False  # Hard reject if entities not found
            
        else:
            prediction = confidence >= self.config.entailment_threshold
        
        # Step 7: Determine evidence type
        if max_contradiction > 0.7 and max_contradiction > max_entailment:
            evidence_type = "contradiction"
        elif confidence >= self.config.entailment_threshold:
            evidence_type = "entailment"
        elif max_entailment > 0.3:
            evidence_type = "weak_entailment"
        else:
            evidence_type = "neutral"
        
        # Append entity status to evidence type
        if not both_found:
            if not subject_found and not object_found:
                evidence_type = f"{evidence_type}_no_entities"
            elif not subject_found:
                evidence_type = f"{evidence_type}_no_subject"
            elif not object_found:
                evidence_type = f"{evidence_type}_no_object"
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "max_entailment": max_entailment,
            "max_contradiction": max_contradiction,
            "best_sentence": best_sentence,
            "best_premise_type": best_premise_type,
            "evidence_type": evidence_type,
            "sentences_evaluated": len(sentences_with_entities),
            "sentences_with_both_entities": sentences_with_both,
            "sentences_with_subject": sentences_with_subject,
            "sentences_with_object": sentences_with_object,
            "combinations_evaluated": len(premise_results),
            "subject_found": subject_found,
            "object_found": object_found,
            "entity_penalty_applied": entity_penalty_applied,
            "sentence_scores": premise_results if self.config.verbose else []
        }
    
    def _empty_result(self, reason: str) -> Dict[str, Any]:
        """Return an empty/negative result with the given reason."""
        return {
            "prediction": False,
            "confidence": 0.0,
            "max_entailment": 0.0,
            "max_contradiction": 0.0,
            "best_sentence": None,
            "best_premise_type": "none",
            "evidence_type": reason,
            "sentences_evaluated": 0,
            "sentences_with_both_entities": 0,
            "sentences_with_subject": 0,
            "sentences_with_object": 0,
            "combinations_evaluated": 0,
            "subject_found": False,
            "object_found": False,
            "entity_penalty_applied": False,
            "sentence_scores": []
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
    evidence_type: str = "unknown"
    best_premise_type: str = "unknown"
    sentences_evaluated: int = 0
    sentences_with_both_entities: int = 0
    sentences_with_subject: int = 0
    sentences_with_object: int = 0
    combinations_evaluated: int = 0
    subject_found: bool = False
    object_found: bool = False
    entity_penalty_applied: bool = False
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
        
        # Get ALL synonyms for sentence filtering
        subject_synonyms = synonym_resolver.get_synonyms(subject, subject_curie)
        object_synonyms = synonym_resolver.get_synonyms(obj, object_curie)
        
        # Get MATCHED synonyms (those that appear in the abstract) for hypothesis construction
        # This helps the NLI model understand entity equivalences that are actually relevant
        subject_matched = synonym_resolver.get_matched_synonyms(subject, abstract, subject_curie)
        object_matched = synonym_resolver.get_matched_synonyms(obj, abstract, object_curie)
        
        # Create hypothesis using matched synonyms
        hypothesis = nli_evaluator.create_hypothesis(
            subject, predicate, obj, subject_matched, object_matched
        )
        
        # Run NLI evaluation (timed) - uses ALL synonyms for sentence filtering
        start_time = time.time()
        nli_result = nli_evaluator.evaluate_abstract(
            abstract, hypothesis, subject_synonyms, object_synonyms
        )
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
            abstract_available=True,
            evidence_type=nli_result.get("evidence_type", "unknown"),
            best_premise_type=nli_result.get("best_premise_type", "unknown"),
            sentences_evaluated=nli_result.get("sentences_evaluated", 0),
            sentences_with_both_entities=nli_result.get("sentences_with_both_entities", 0),
            sentences_with_subject=nli_result.get("sentences_with_subject", 0),
            sentences_with_object=nli_result.get("sentences_with_object", 0),
            combinations_evaluated=nli_result.get("combinations_evaluated", 0),
            subject_found=nli_result.get("subject_found", False),
            object_found=nli_result.get("object_found", False),
            entity_penalty_applied=nli_result.get("entity_penalty_applied", False)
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
    
    # Entity filtering statistics
    print(f"\n--- Entity Filtering Statistics ---")
    total_sentences_evaluated = sum(r.sentences_evaluated for r in evaluable_results)
    total_with_both = sum(r.sentences_with_both_entities for r in evaluable_results)
    total_with_subject = sum(r.sentences_with_subject for r in evaluable_results)
    total_with_object = sum(r.sentences_with_object for r in evaluable_results)
    total_combinations = sum(r.combinations_evaluated for r in evaluable_results)
    
    avg_sentences = total_sentences_evaluated / len(evaluable_results) if evaluable_results else 0
    avg_with_both = total_with_both / len(evaluable_results) if evaluable_results else 0
    avg_combinations = total_combinations / len(evaluable_results) if evaluable_results else 0
    
    print(f"Avg sentences with entity mentions: {avg_sentences:.1f}")
    print(f"Avg sentences with BOTH entities: {avg_with_both:.1f}")
    print(f"Avg premise combinations evaluated: {avg_combinations:.1f}")
    print(f"Total sentences with subject: {total_with_subject}")
    print(f"Total sentences with object: {total_with_object}")
    print(f"Total sentences with both: {total_with_both}")
    print(f"Total premise combinations: {total_combinations}")
    
    # Premise type breakdown (which combination strategy worked best)
    print(f"\n--- Best Premise Type Breakdown ---")
    premise_type_counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in evaluable_results:
        premise_type_counts[r.best_premise_type]["total"] += 1
        if r.prediction == r.ground_truth:
            premise_type_counts[r.best_premise_type]["correct"] += 1
    
    for ptype, stats in sorted(premise_type_counts.items(), key=lambda x: -x[1]["total"]):
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"  {ptype}: {stats['total']} cases, {acc:.1%} accuracy")
    
    # Entity verification statistics
    print(f"\n--- Entity Verification Statistics ---")
    both_found_count = sum(1 for r in evaluable_results if r.subject_found and r.object_found)
    subject_only_count = sum(1 for r in evaluable_results if r.subject_found and not r.object_found)
    object_only_count = sum(1 for r in evaluable_results if not r.subject_found and r.object_found)
    neither_count = sum(1 for r in evaluable_results if not r.subject_found and not r.object_found)
    penalty_applied_count = sum(1 for r in evaluable_results if r.entity_penalty_applied)
    
    print(f"Both entities found: {both_found_count} ({both_found_count/len(evaluable_results)*100:.1f}%)")
    print(f"Subject only found: {subject_only_count} ({subject_only_count/len(evaluable_results)*100:.1f}%)")
    print(f"Object only found: {object_only_count} ({object_only_count/len(evaluable_results)*100:.1f}%)")
    print(f"Neither found: {neither_count} ({neither_count/len(evaluable_results)*100:.1f}%)")
    print(f"Entity penalty applied: {penalty_applied_count}")
    
    # Accuracy by entity found status
    print(f"\n--- Accuracy by Entity Status ---")
    for status, filter_func in [
        ("Both found", lambda r: r.subject_found and r.object_found),
        ("Subject only", lambda r: r.subject_found and not r.object_found),
        ("Object only", lambda r: not r.subject_found and r.object_found),
        ("Neither found", lambda r: not r.subject_found and not r.object_found),
    ]:
        subset = [r for r in evaluable_results if filter_func(r)]
        if subset:
            correct = sum(1 for r in subset if r.prediction == r.ground_truth)
            print(f"  {status}: {correct}/{len(subset)} correct ({correct/len(subset)*100:.1f}%)")
    
    # Evidence type breakdown
    print(f"\n--- Evidence Type Breakdown ---")
    evidence_counts = defaultdict(int)
    for r in evaluable_results:
        evidence_counts[r.evidence_type] += 1
    for ev_type, count in sorted(evidence_counts.items(), key=lambda x: -x[1]):
        print(f"  {ev_type}: {count} ({count/len(evaluable_results)*100:.1f}%)")
    
    # Analysis of errors by evidence type
    print(f"\n--- Error Analysis by Evidence Type ---")
    for ev_type in sorted(evidence_counts.keys()):
        type_results = [r for r in evaluable_results if r.evidence_type == ev_type]
        type_correct = sum(1 for r in type_results if r.prediction == r.ground_truth)
        type_total = len(type_results)
        if type_total > 0:
            print(f"  {ev_type}: {type_correct}/{type_total} correct ({type_correct/type_total*100:.1f}%)")
    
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
        "entity_filtering": {
            "avg_sentences_with_entities": avg_sentences,
            "avg_sentences_with_both_entities": avg_with_both,
            "avg_combinations_evaluated": avg_combinations,
            "total_sentences_with_subject": total_with_subject,
            "total_sentences_with_object": total_with_object,
            "total_sentences_with_both_entities": total_with_both,
            "total_combinations_evaluated": total_combinations
        },
        "premise_type_breakdown": {
            ptype: {"total": stats["total"], "correct": stats["correct"], 
                    "accuracy": stats["correct"] / stats["total"] if stats["total"] > 0 else 0}
            for ptype, stats in premise_type_counts.items()
        },
        "evidence_type_breakdown": dict(evidence_counts),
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
                "best_premise_type": r.best_premise_type,
                "nli_time_seconds": r.nli_time_seconds,
                "hypothesis": r.hypothesis,
                "abstract_available": r.abstract_available,
                "evidence_type": r.evidence_type,
                "sentences_evaluated": r.sentences_evaluated,
                "sentences_with_both_entities": r.sentences_with_both_entities,
                "sentences_with_subject": r.sentences_with_subject,
                "sentences_with_object": r.sentences_with_object,
                "combinations_evaluated": r.combinations_evaluated,
                "subject_found": r.subject_found,
                "object_found": r.object_found,
                "entity_penalty_applied": r.entity_penalty_applied,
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
    parser.add_argument(
        "--require-both-entities",
        action="store_true",
        default=True,
        help="Require both entities to be found for positive prediction (default: True)"
    )
    parser.add_argument(
        "--no-require-both-entities",
        action="store_true",
        help="Don't require both entities to be found"
    )
    parser.add_argument(
        "--entity-penalty",
        type=float,
        default=0.5,
        help="Penalty multiplier when entities not found (default: 0.5)"
    )
    
    args = parser.parse_args()
    
    # Handle require_both_entities flag
    require_both = True
    if args.no_require_both_entities:
        require_both = False
    
    # Create config
    config = Config(
        model_name=args.model,
        entailment_threshold=args.threshold,
        aggregation_strategy=args.aggregation,
        ncbi_email=args.email,
        ncbi_api_key=args.api_key,
        verbose=args.verbose,
        device="cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"),
        require_both_entities=require_both,
        entity_not_found_penalty=args.entity_penalty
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