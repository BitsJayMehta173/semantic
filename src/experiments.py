import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple
from src.dataset import CompressionDatasetGenerator
from src.compression import SemanticCompressionEngine
from src.evaluation import SemanticEvaluator
from src.reconstruction import SemanticReconstructor

class ResearchExperimentRunner:
    def __init__(self, output_dir: str = "./experiments_output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.evaluator = SemanticEvaluator()
        self.compressor = SemanticCompressionEngine()
        
    def run_compression_levels_experiment(self, reconstructor: SemanticReconstructor, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """
        Experiment 1: Compares Mild, Medium, and Aggressive compression levels.
        Evaluates compression ratio vs meaning preservation (BLEU, ROUGE, Cosine Similarity).
        """
        print("\n--- Running Experiment 1: Compression Levels vs. Meaning Preservation ---")
        levels = ["mild", "medium", "aggressive"]
        records = []
        
        for level in levels:
            print(f"Evaluating reconstruction quality for '{level}' compression...")
            originals = dataset_df["original"].tolist()
            compressed = dataset_df[level].tolist()
            
            # Perform neural reconstruction for each compressed text
            reconstructed = []
            for comp in compressed:
                recon = reconstructor.reconstruct(comp)
                reconstructed.append(recon)
                
            # Run dataset-level evaluation
            eval_df = self.evaluator.evaluate_dataset(originals, compressed, reconstructed)
            summary = self.evaluator.summarize_results(eval_df)
            summary["level"] = level
            records.append(summary)
            
            # Save raw results
            eval_df.to_csv(os.path.join(self.output_dir, f"raw_results_{level}.csv"), index=False)
            
        summary_df = pd.DataFrame(records)
        summary_df.to_csv(os.path.join(self.output_dir, "compression_levels_summary.csv"), index=False)
        print("Summary of Results:")
        print(summary_df)
        
        # Plot and save figure
        self.plot_compression_vs_similarity(summary_df)
        return summary_df

    def plot_compression_vs_similarity(self, summary_df: pd.DataFrame):
        """Generates a beautiful publication-grade plot for Exp 1."""
        plt.figure(figsize=(10, 6), dpi=150)
        # We want to show how semantic similarity and BLEU change as we decrease tokens kept
        # Reverse the compression ratio for a logical 'Aggressiveness' reading from left to right
        summary_df = summary_df.sort_values(by="compression_ratio", ascending=False)
        
        x = summary_df["compression_ratio"]
        y_sim = summary_df["semantic_similarity"]
        y_bleu = summary_df["bleu4"]
        y_rouge = summary_df["rougeL"]
        labels = summary_df["level"].str.capitalize()
        
        # Dual plot
        plt.plot(x, y_sim, marker='o', linewidth=2.5, color='#4A90E2', label='Semantic Similarity (SBERT)')
        plt.plot(x, y_bleu, marker='s', linewidth=2.0, linestyle='--', color='#E2844A', label='BLEU-4 Score')
        plt.plot(x, y_rouge, marker='^', linewidth=2.0, linestyle=':', color='#50E3C2', label='ROUGE-L Score')
        
        for i, txt in enumerate(labels):
            plt.annotate(
                f"  {txt}\n  (Ratio: {x.iloc[i]:.2f})", 
                (x.iloc[i], y_sim.iloc[i]),
                textcoords="offset points", 
                xytext=(-15, 10), 
                ha='center',
                fontsize=9,
                weight='bold'
            )
            
        plt.xlabel("Compression Ratio (Tokens Kept / Original Words)", fontsize=12, labelpad=10)
        plt.ylabel("Performance Metrics Score", fontsize=12, labelpad=10)
        plt.title("Semantic Reconstruction Quality vs. Compression Rate", fontsize=14, weight='bold', pad=15)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend(loc='lower left', frameon=True, shadow=True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "compression_vs_similarity.png"), bbox_inches='tight')
        plt.close()
        print(f"Saved Experiment 1 plot to: {self.output_dir}/compression_vs_similarity.png")

    def run_pos_importance_experiment(self, reconstructor: SemanticReconstructor, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """
        Experiment 2: Examines which Parts of Speech are critical for meaning preservation.
        We compress raw sentences by *omitting* specific categories (Nouns, Verbs, or Adj/Advs)
        and evaluate semantic recovery.
        """
        print("\n--- Running Experiment 2: POS Importance Analysis ---")
        originals = dataset_df["original"].tolist()
        
        pos_configurations = {
            "keep_all": ["NOUN", "PROPN", "VERB", "ADJ", "ADV"],
            "omit_nouns": ["VERB", "ADJ", "ADV"],
            "omit_verbs": ["NOUN", "PROPN", "ADJ", "ADV"],
            "omit_modifiers": ["NOUN", "PROPN", "VERB"]
        }
        
        records = []
        for name, allowed in pos_configurations.items():
            print(f"Running POS config: {name}...")
            
            # Manually compress keeping only the allowed POS
            compressed = []
            for orig in originals:
                doc = self.compressor.nlp(orig)
                filtered = [t.text for t in doc if t.pos_ in allowed and not t.is_punct]
                compressed_str = " ".join(filtered) if filtered else "hello" # dummy fallback
                compressed.append(compressed_str)
                
            # Reconstruct
            reconstructed = [reconstructor.reconstruct(comp) for comp in compressed]
            
            # Evaluate
            eval_df = self.evaluator.evaluate_dataset(originals, compressed, reconstructed)
            summary = self.evaluator.summarize_results(eval_df)
            summary["config"] = name
            records.append(summary)
            
        summary_df = pd.DataFrame(records)
        summary_df.to_csv(os.path.join(self.output_dir, "pos_importance_summary.csv"), index=False)
        print("POS Importance Summary:")
        print(summary_df)
        
        # Plot bar chart
        self.plot_pos_importance(summary_df)
        return summary_df

    def plot_pos_importance(self, summary_df: pd.DataFrame):
        """Generates a beautiful comparison plot for Exp 2."""
        plt.figure(figsize=(9, 5.5), dpi=150)
        sns.set_theme(style="whitegrid")
        
        # Melting for seaborn plotting
        df_melted = summary_df.melt(
            id_vars=["config"], 
            value_vars=["semantic_similarity", "bleu4"],
            var_name="Metric", 
            value_name="Score"
        )
        
        df_melted["Metric"] = df_melted["Metric"].replace({
            "semantic_similarity": "Semantic Similarity (SBERT)",
            "bleu4": "BLEU-4 Score"
        })
        
        df_melted["config"] = df_melted["config"].replace({
            "keep_all": "All Key POS\n(Noun+Verb+Mod)",
            "omit_nouns": "Omit Nouns\n(Verb+Mod only)",
            "omit_verbs": "Omit Verbs\n(Noun+Mod only)",
            "omit_modifiers": "Omit Modifiers\n(Noun+Verb only)"
        })
        
        ax = sns.barplot(
            x="config", 
            y="Score", 
            hue="Metric", 
            data=df_melted,
            palette=["#4E79A7", "#F28E2B"]
        )
        
        plt.title("Impact of POS Category Omission on Sentence Reconstruction", fontsize=13, weight='bold', pad=15)
        plt.xlabel("Linguistic Compression Configurations", fontsize=11, labelpad=10)
        plt.ylabel("Evaluation Score", fontsize=11, labelpad=10)
        plt.ylim(0, 1.1)
        
        # Annotate actual scores on bars
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.2f}",
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', 
                    va='bottom', 
                    fontsize=9, 
                    weight='bold', 
                    xytext=(0, 3),
                    textcoords='offset points'
                )
                
        plt.legend(loc='upper right', shadow=True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "pos_importance_analysis.png"), bbox_inches='tight')
        plt.close()
        print(f"Saved Experiment 2 plot to: {self.output_dir}/pos_importance_analysis.png")

    def run_graph_vs_flat_experiment(self, reconstructor: SemanticReconstructor, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """
        Experiment 3: Compares Flat Keyword Sequence vs Serialized Graph representation format.
        Does providing dependency structural links (triples) boost reconstruction grammar & similarity?
        """
        print("\n--- Running Experiment 3: Graph Structure vs. Flat Sequence Comparison ---")
        originals = dataset_df["original"].tolist()
        
        # Prepare two input styles:
        # Style A: Flat representation (medium keywords, e.g. "boy market apples")
        flat_inputs = dataset_df["medium"].tolist()
        
        # Style B: Graph-based triples representation (e.g. "boy nsubj market ; apples dobj market")
        graph_inputs = []
        for orig in originals:
            graph = self.compressor.build_semantic_graph(orig)
            triples = self.compressor.serialize_triples(graph)
            graph_inputs.append(triples)
            
        print("Reconstructing from Flat Keyword Sequences...")
        recon_flat = [reconstructor.reconstruct(flat) for flat in flat_inputs]
        
        print("Reconstructing from Serialized Graph Triples...")
        recon_graph = [reconstructor.reconstruct(graph) for graph in graph_inputs]
        
        # Evaluate Flat
        eval_flat = self.evaluator.evaluate_dataset(originals, flat_inputs, recon_flat)
        summary_flat = self.evaluator.summarize_results(eval_flat)
        summary_flat["format"] = "Flat Keywords"
        
        # Evaluate Graph
        eval_graph = self.evaluator.evaluate_dataset(originals, graph_inputs, recon_graph)
        summary_graph = self.evaluator.summarize_results(eval_graph)
        summary_graph["format"] = "Serialized Graph Triples"
        
        summary_df = pd.DataFrame([summary_flat, summary_graph])
        summary_df.to_csv(os.path.join(self.output_dir, "graph_vs_flat_summary.csv"), index=False)
        print("Graph vs Flat Comparison Summary:")
        print(summary_df)
        
        # Plot comparison
        self.plot_graph_vs_flat(summary_df)
        return summary_df

    def plot_graph_vs_flat(self, summary_df: pd.DataFrame):
        """Generates comparison plot for Exp 3."""
        plt.figure(figsize=(7, 5), dpi=150)
        
        metrics = ["Semantic Similarity", "BLEU-4 Score", "ROUGE-L Score"]
        flat_scores = [
            summary_df.loc[summary_df["format"] == "Flat Keywords", "semantic_similarity"].values[0],
            summary_df.loc[summary_df["format"] == "Flat Keywords", "bleu4"].values[0],
            summary_df.loc[summary_df["format"] == "Flat Keywords", "rougeL"].values[0]
        ]
        graph_scores = [
            summary_df.loc[summary_df["format"] == "Serialized Graph Triples", "semantic_similarity"].values[0],
            summary_df.loc[summary_df["format"] == "Serialized Graph Triples", "bleu4"].values[0],
            summary_df.loc[summary_df["format"] == "Serialized Graph Triples", "rougeL"].values[0]
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.bar(x - width/2, flat_scores, width, label='Flat Keywords Sequence', color='#E15759')
        plt.bar(x + width/2, graph_scores, width, label='Serialized Graph Triples', color='#59A14F')
        
        plt.ylabel('Evaluation Scores', fontsize=11, labelpad=10)
        plt.title('Reconstruction Performance: Flat Sequences vs. Graph Abstractions', fontsize=12, weight='bold', pad=15)
        plt.xticks(x, metrics)
        plt.ylim(0, 1.1)
        
        # Add labels on top of the bars
        for idx in range(len(metrics)):
            plt.text(idx - width/2, flat_scores[idx] + 0.02, f"{flat_scores[idx]:.2f}", ha='center', weight='bold', fontsize=9)
            plt.text(idx + width/2, graph_scores[idx] + 0.02, f"{graph_scores[idx]:.2f}", ha='center', weight='bold', fontsize=9)
            
        plt.legend(loc='upper right', shadow=True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "graph_vs_flat_comparison.png"), bbox_inches='tight')
        plt.close()
        print(f"Saved Experiment 3 plot to: {self.output_dir}/graph_vs_flat_comparison.png")

    def run_learned_vs_rule_based(self, reconstructor: SemanticReconstructor, dataset_df: pd.DataFrame) -> pd.DataFrame:
        """
        Experiment 4: Learned/Attention Semantic Selection vs Rule-based selection.
        - Rule-based keeps Nouns and Verbs.
        - Centrality/Importance-based keeps the top 50% words ordered by node importance weight.
        """
        print("\n--- Running Experiment 4: Centrality/Attention vs. Rule-Based Semantic Extraction ---")
        originals = dataset_df["original"].tolist()
        
        # Config A: Rule-Based (medium compression, i.e. keeping NOUN, PROPN, VERB, ADJ)
        rule_inputs = dataset_df["medium"].tolist()
        
        # Config B: Centrality Importance-Based (top 50% of content-bearing nodes, sorted chronologically)
        importance_inputs = []
        for orig in originals:
            importance = self.compressor.compute_node_importance(orig)
            # Threshold at median importance score
            scores = list(importance.values())
            if not scores:
                importance_inputs.append(orig)
                continue
            threshold = np.median(scores)
            
            doc = self.compressor.nlp(orig)
            filtered = [t.text for t in doc if not t.is_punct and importance.get(t.text, 0) >= threshold]
            importance_inputs.append(" ".join(filtered) if filtered else orig)
            
        print("Reconstructing from Rule-Based Selections...")
        recon_rule = [reconstructor.reconstruct(comp) for comp in rule_inputs]
        
        print("Reconstructing from Node-Centrality Selections...")
        recon_imp = [reconstructor.reconstruct(comp) for comp in importance_inputs]
        
        # Evaluate Rule
        eval_rule = self.evaluator.evaluate_dataset(originals, rule_inputs, recon_rule)
        summary_rule = self.evaluator.summarize_results(eval_rule)
        summary_rule["approach"] = "Rule-Based POS Filter"
        
        # Evaluate Importance
        eval_imp = self.evaluator.evaluate_dataset(originals, importance_inputs, recon_imp)
        summary_imp = self.evaluator.summarize_results(eval_imp)
        summary_imp["approach"] = "Centrality-Weighted Selection"
        
        summary_df = pd.DataFrame([summary_rule, summary_imp])
        summary_df.to_csv(os.path.join(self.output_dir, "learned_vs_rule_summary.csv"), index=False)
        print("Learned vs Rule Summary:")
        print(summary_df)
        
        # Plot and save bar charts
        self.plot_learned_vs_rule(summary_df)
        return summary_df

    def plot_learned_vs_rule(self, summary_df: pd.DataFrame):
        """Generates plots for Exp 4."""
        plt.figure(figsize=(7, 5), dpi=150)
        
        metrics = ["Semantic Similarity", "BLEU-4 Score", "ROUGE-L Score"]
        rule_scores = [
            summary_df.loc[summary_df["approach"] == "Rule-Based POS Filter", "semantic_similarity"].values[0],
            summary_df.loc[summary_df["approach"] == "Rule-Based POS Filter", "bleu4"].values[0],
            summary_df.loc[summary_df["approach"] == "Rule-Based POS Filter", "rougeL"].values[0]
        ]
        imp_scores = [
            summary_df.loc[summary_df["approach"] == "Centrality-Weighted Selection", "semantic_similarity"].values[0],
            summary_df.loc[summary_df["approach"] == "Centrality-Weighted Selection", "bleu4"].values[0],
            summary_df.loc[summary_df["approach"] == "Centrality-Weighted Selection", "rougeL"].values[0]
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.bar(x - width/2, rule_scores, width, label='Rule-Based POS Filter', color='#76B7B2')
        plt.bar(x + width/2, imp_scores, width, label='Centrality-Weighted Selection', color='#B07AA1')
        
        plt.ylabel('Evaluation Scores', fontsize=11, labelpad=10)
        plt.title('Semantic Extraction Strategies Comparison', fontsize=12, weight='bold', pad=15)
        plt.xticks(x, metrics)
        plt.ylim(0, 1.1)
        
        for idx in range(len(metrics)):
            plt.text(idx - width/2, rule_scores[idx] + 0.02, f"{rule_scores[idx]:.2f}", ha='center', weight='bold', fontsize=9)
            plt.text(idx + width/2, imp_scores[idx] + 0.02, f"{imp_scores[idx]:.2f}", ha='center', weight='bold', fontsize=9)
            
        plt.legend(loc='upper right', shadow=True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "learned_vs_rule_comparison.png"), bbox_inches='tight')
        plt.close()
        print(f"Saved Experiment 4 plot to: {self.output_dir}/learned_vs_rule_comparison.png")
