import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, Any

class SemanticGraphVisualizer:
    @staticmethod
    def plot_semantic_graph(G: nx.DiGraph, title: str = "Semantic Graph", save_path: str = None):
        """Plots a NetworkX dependency/semantic graph beautifully with spring layout."""
        if len(G) == 0:
            print("Empty graph. Cannot plot.")
            return

        plt.figure(figsize=(10, 7), dpi=150)
        
        # Choose a clean spring layout
        pos = nx.spring_layout(G, seed=42, k=1.0)
        
        # Draw nodes colored by POS categories
        pos_colors = {
            "NOUN": "#4E79A7",
            "PROPN": "#A0CBE8",
            "VERB": "#F28E2B",
            "ADJ": "#F5C6A5",
            "ADV": "#59A14F",
            "PRON": "#8CD17D"
        }
        
        node_colors = []
        node_labels = {}
        for node, data in G.nodes(data=True):
            pos_tag = data.get("pos", "UNK")
            node_colors.append(pos_colors.get(pos_tag, "#BAB0AC"))
            
            # Label node with word + importance weight
            w = data.get("weight", 0.5)
            node_labels[node] = f"{node}\n({pos_tag}:{w})"

        # Draw nodes
        nx.draw_networkx_nodes(
            G, 
            pos, 
            node_color=node_colors, 
            node_size=3200, 
            edgecolors="black", 
            linewidths=1.5,
            alpha=0.9
        )
        
        # Draw node labels
        nx.draw_networkx_labels(
            G, 
            pos, 
            labels=node_labels, 
            font_size=8, 
            font_weight="bold",
            font_color="black"
        )
        
        # Draw edges with labels
        nx.draw_networkx_edges(
            G, 
            pos, 
            arrowstyle="->", 
            arrowsize=18, 
            edge_color="#4E79A7", 
            width=2.0, 
            alpha=0.8
        )
        
        edge_labels = {}
        for u, v, data in G.edges(data=True):
            label = data.get("label", "dep")
            weight = data.get("weight", 0.0)
            edge_labels[(u, v)] = f"{label}\n({weight})"
            
        nx.draw_networkx_edge_labels(
            G, 
            pos, 
            edge_labels=edge_labels, 
            font_size=7, 
            font_color="red"
        )
        
        plt.title(title, fontsize=14, weight='bold', pad=15)
        plt.axis("off")
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Saved semantic graph plot to: {save_path}")
            
        plt.close()

    @staticmethod
    def plot_reconstruction_pipeline(
        original: str, 
        G: nx.DiGraph, 
        reconstructed: str, 
        similarity: float, 
        save_path: str = None
    ):
        """
        Plots a beautiful unified visual report showing the complete flow:
        Original Sentence -> Sparse Semantic Graph -> Reconstructed Sentence.
        """
        fig = plt.figure(figsize=(12, 9), dpi=150)
        
        # Use GridSpec to align text and graph beautifully
        grid = plt.GridSpec(3, 1, height_ratios=[1, 4, 1], hspace=0.4)
        
        # Panel 1: Original Sentence Card
        ax_orig = fig.add_subplot(grid[0])
        ax_orig.text(
            0.5, 0.5, 
            f"Original Sentence:\n\n\"{original}\"", 
            ha='center', va='center', 
            fontsize=12, weight='bold',
            bbox=dict(boxstyle="round,pad=1.0", facecolor="#E1F5FE", edgecolor="#0288D1", lw=1.5)
        )
        ax_orig.axis("off")
        ax_orig.set_title("STEP 1: Original Language Input", fontsize=11, weight='bold', color="#0288D1", loc="left")
        
        # Panel 2: Semantic Graph Visualization
        ax_graph = fig.add_subplot(grid[1])
        if len(G) > 0:
            pos = nx.spring_layout(G, seed=42, k=1.0)
            pos_colors = {"NOUN": "#4E79A7", "PROPN": "#A0CBE8", "VERB": "#F28E2B", "ADJ": "#F5C6A5", "ADV": "#59A14F", "PRON": "#8CD17D"}
            
            node_colors = []
            node_labels = {}
            for node, data in G.nodes(data=True):
                pos_tag = data.get("pos", "UNK")
                node_colors.append(pos_colors.get(pos_tag, "#BAB0AC"))
                w = data.get("weight", 0.5)
                node_labels[node] = f"{node}\n({pos_tag}:{w})"

            nx.draw_networkx_nodes(G, pos, ax=ax_graph, node_color=node_colors, node_size=3200, edgecolors="black", linewidths=1.5, alpha=0.9)
            nx.draw_networkx_labels(G, pos, ax=ax_graph, labels=node_labels, font_size=8, font_weight="bold")
            nx.draw_networkx_edges(G, pos, ax=ax_graph, arrowstyle="->", arrowsize=18, edge_color="#4E79A7", width=2.0, alpha=0.8)
            
            edge_labels = {}
            for u, v, data in G.edges(data=True):
                edge_labels[(u, v)] = f"{data.get('label', 'dep')}\n({data.get('weight', 0.0)})"
            nx.draw_networkx_edge_labels(G, pos, ax=ax_graph, edge_labels=edge_labels, font_size=7, font_color="red")
        else:
            ax_graph.text(0.5, 0.5, "Empty Graph", ha='center', va='center')
            
        ax_graph.axis("off")
        ax_graph.set_title("STEP 2: Sparse Semantic Compression & Mind Mapping", fontsize=11, weight='bold', color="#0288D1", loc="left")
        
        # Panel 3: Reconstructed Sentence Card
        ax_recon = fig.add_subplot(grid[2])
        sim_color = "#2E7D32" if similarity >= 0.8 else "#EF6C00"
        ax_recon.text(
            0.5, 0.5, 
            f"Neural Reconstructed Sentence:\n\"{reconstructed}\"\n\nSemantic Similarity Score: {similarity:.4f}", 
            ha='center', va='center', 
            fontsize=12, weight='bold',
            bbox=dict(boxstyle="round,pad=1.0", facecolor="#E8F5E9", edgecolor=sim_color, lw=1.5)
        )
        ax_recon.axis("off")
        ax_recon.set_title("STEP 3: Transformer Reconstruction & Semantic Validation", fontsize=11, weight='bold', color=sim_color, loc="left")
        
        plt.suptitle("Semantic Skeleton Reconstruction System Pipeline", fontsize=14, weight='bold', y=0.96)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Saved unified pipeline plot to: {save_path}")
            
        plt.close()
