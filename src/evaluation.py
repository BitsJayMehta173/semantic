import numpy as np
import pandas as pd
from typing import List, Dict, Any
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

class SemanticEvaluator:
    def __init__(self, sentence_transformer_model: str = "all-MiniLM-L6-v2"):
        # Load SentenceTransformer for semantic similarity
        print(f"Loading SentenceTransformer: {sentence_transformer_model}...")
        self.encoder = SentenceTransformer(sentence_transformer_model)
        
        # Load Rouge Scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        
        # Setup NLTK Smoothing Function for BLEU
        self.smooth_fn = SmoothingFunction().method1

    def calculate_bleu(self, reference: str, candidate: str) -> float:
        """Calculates BLEU-4 score using NLTK sentence-level bleu with smoothing."""
        ref_tokens = reference.lower().split()
        cand_tokens = candidate.lower().split()
        if not ref_tokens or not cand_tokens:
            return 0.0
        # Reference expects a list of token lists (multiple reference sentences are possible)
        return float(sentence_bleu([ref_tokens], cand_tokens, smoothing_function=self.smooth_fn))

    def calculate_rouge(self, reference: str, candidate: str) -> Dict[str, float]:
        """Calculates ROUGE-1, ROUGE-2, and ROUGE-L fmeasures."""
        scores = self.rouge_scorer.score(reference, candidate)
        return {
            "rouge1": float(scores["rouge1"].fmeasure),
            "rouge2": float(scores["rouge2"].fmeasure),
            "rougeL": float(scores["rougeL"].fmeasure)
        }

    def calculate_semantic_similarity(self, text_a: str, text_b: str) -> float:
        """Calculates the cosine similarity between the embeddings of two sentences."""
        emb_a = self.encoder.encode(text_a, convert_to_tensor=True)
        emb_b = self.encoder.encode(text_b, convert_to_tensor=True)
        similarity = cos_sim(emb_a, emb_b)
        return float(similarity.item())

    def evaluate_sentence(self, original: str, compressed: str, reconstructed: str) -> Dict[str, float]:
        """Runs a complete evaluation sequence for a single sentence triplet."""
        orig_words = original.split()
        comp_words = compressed.split()
        
        comp_ratio = len(comp_words) / len(orig_words) if orig_words else 0.0
        
        bleu = self.calculate_bleu(original, reconstructed)
        rouge = self.calculate_rouge(original, reconstructed)
        semantic_sim = self.calculate_semantic_similarity(original, reconstructed)
        
        return {
            "compression_ratio": round(comp_ratio, 4),
            "bleu4": round(bleu, 4),
            "rouge1": round(rouge["rouge1"], 4),
            "rouge2": round(rouge["rouge2"], 4),
            "rougeL": round(rouge["rougeL"], 4),
            "semantic_similarity": round(semantic_sim, 4),
            "information_loss": round(1.0 - semantic_sim, 4)
        }

    def evaluate_dataset(self, originals: List[str], compressed_list: List[str], reconstructed_list: List[str]) -> pd.DataFrame:
        """
        Runs complete evaluation across lists of sentences and compiles a beautiful structured DataFrame.
        """
        assert len(originals) == len(compressed_list) == len(reconstructed_list), "Input lists must have identical length"
        
        results = []
        for i, (orig, comp, recon) in enumerate(zip(originals, compressed_list, reconstructed_list)):
            metrics = self.evaluate_sentence(orig, comp, recon)
            metrics["original"] = orig
            metrics["compressed"] = comp
            metrics["reconstructed"] = recon
            results.append(metrics)
            
        return pd.DataFrame(results)

    def summarize_results(self, eval_df: pd.DataFrame) -> Dict[str, float]:
        """Averages and summarizes the evaluation metrics from a detailed results DataFrame."""
        numeric_cols = ["compression_ratio", "bleu4", "rouge1", "rouge2", "rougeL", "semantic_similarity", "information_loss"]
        summary = eval_df[numeric_cols].mean().to_dict()
        # Round values for nice clean display
        return {k: round(v, 4) for k, v in summary.items()}
