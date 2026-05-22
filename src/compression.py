import spacy
import spacy.cli
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Any

class SemanticCompressionEngine:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            spacy.cli.download(spacy_model)
            self.nlp = spacy.load(spacy_model)

    def analyze_sentence(self, sentence: str) -> List[Dict[str, Any]]:
        """Performs token-level POS tagging, dependency parsing, and semantic roles extraction."""
        doc = self.nlp(sentence)
        analysis = []
        for token in doc:
            analysis.append({
                "text": token.text,
                "lemma": token.lemma_,
                "pos": token.pos_,
                "dep": token.dep_,
                "head": token.head.text,
                "head_pos": token.head.pos_,
                "index": token.i
            })
        return analysis

    def compute_node_importance(self, sentence: str) -> Dict[str, float]:
        """
        Computes semantic importance weights for each word.
        Integrates:
        1. POS-based priority weighting.
        2. Graph centrality (degree) within the dependency tree.
        """
        doc = self.nlp(sentence)
        G = nx.DiGraph()
        
        # Build dependency tree using NetworkX
        for token in doc:
            if not token.is_punct and not token.is_space:
                G.add_node(token.text, pos=token.pos_)
                # Draw edge from head to child
                if token.head.text != token.text and not token.head.is_punct and not token.head.is_space:
                    G.add_edge(token.head.text, token.text, dep=token.dep_)
                    
        # POS weight dictionary
        pos_weights = {
            "NOUN": 1.0, "PROPN": 1.2, "VERB": 1.0, 
            "ADJ": 0.8, "ADV": 0.6, "PRON": 0.5,
            "AUX": 0.2, "DET": 0.1, "ADP": 0.3, "CONJ": 0.2, "CCONJ": 0.2
        }
        
        # Calculate degree centrality
        if len(G) > 0:
            degree_cent = nx.degree_centrality(G)
        else:
            degree_cent = {token.text: 0.0 for token in doc}
            
        importance_scores = {}
        for token in doc:
            if token.is_punct or token.is_space:
                continue
            pw = pos_weights.get(token.pos_, 0.1)
            dc = degree_cent.get(token.text, 0.0)
            
            # Combine POS weight and centrality (equal parts)
            importance_scores[token.text] = 0.5 * pw + 0.5 * dc
            
        return importance_scores

    def build_semantic_graph(self, sentence: str) -> nx.DiGraph:
        """
        Constructs a NetworkX directed graph containing:
        - Nodes: semantic concepts (keywords), with POS attributes and importance weights.
        - Edges: semantic relations, labeled with dependency relations and semantic weight.
        """
        doc = self.nlp(sentence)
        importance = self.compute_node_importance(sentence)
        G = nx.DiGraph()
        
        # Define keywords based on importance score threshold or critical POS
        keywords = {t.text for t in doc if t.pos_ in ["NOUN", "PROPN", "VERB", "ADJ"] and not t.is_punct}
        
        # If no keywords found, fallback to all words
        if not keywords:
            keywords = {t.text for t in doc if not t.is_punct}
            
        # Add nodes with metadata
        for token in doc:
            if token.text in keywords:
                G.add_node(
                    token.text,
                    pos=token.pos_,
                    weight=round(importance.get(token.text, 0.5), 3)
                )
                
        # Add edges for grammatical relationships between keywords
        for token in doc:
            if token.text in keywords:
                head = token.head.text
                if head in keywords and head != token.text:
                    # Semantic relation weight is calculated as the product of node weights
                    w_child = importance.get(token.text, 0.5)
                    w_head = importance.get(head, 0.5)
                    edge_weight = round(w_child * w_head, 3)
                    
                    G.add_edge(
                        head,
                        token.text,
                        label=token.dep_,
                        weight=edge_weight
                    )
                    
        return G

    def serialize_graph(self, G: nx.DiGraph) -> str:
        """
        Converts the NetworkX semantic graph structure into a serialized flat string representation
        that can be fed as a text prompt into a transformer model.
        Format: "nodes: [node (pos:weight), ...] | edges: [src -(label:weight)-> dest, ...]"
        """
        if len(G) == 0:
            return ""
            
        node_strs = []
        for node, data in G.nodes(data=True):
            node_strs.append(f"{node} ({data.get('pos', 'UNK')}:{data.get('weight', 0)})")
            
        edge_strs = []
        for u, v, data in G.edges(data=True):
            edge_strs.append(f"{u} -({data.get('label', 'dep')}:{data.get('weight', 0)})-> {v}")
            
        nodes_part = ", ".join(node_strs)
        edges_part = ", ".join(edge_strs) if edge_strs else "none"
        
        return f"nodes: [{nodes_part}] | edges: [{edges_part}]"
        
    def serialize_triples(self, G: nx.DiGraph) -> str:
        """
        Alternative compact serialization style based on simple semantic triples.
        Format: "src relation dest; ..."
        """
        triples = []
        for u, v, data in G.edges(data=True):
            # Clean relation label (e.g. nsubj -> subject_of, dobj -> object_of)
            rel = data.get('label', 'related_to')
            triples.append(f"{u} {rel} {v}")
        if not triples:
            # Fallback to listing nodes if no relationships are established
            return ", ".join(list(G.nodes()))
        return " ; ".join(triples)
