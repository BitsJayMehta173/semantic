# 🧠 Semantic Skeleton Reconstruction System

> **Research Question:** *"What is the minimum semantic representation required to reconstruct understandable, grammatically correct natural language?"*

A research-grade AI/ML/DL system that compresses natural language into sparse semantic representations and reconstructs full sentences using a transformer-based deep learning model — **without hardcoded templates**.

---

## 📖 Overview

Traditional text compression operates at the byte or token level. This project takes a fundamentally different approach: **semantic compression**. We strip sentences down to their meaning-critical skeleton — just the key concepts — and train a neural network to regenerate everything else: grammar, fillers, tense, prepositions, and natural flow.

### Example

```
Original:    "The boy went to the market to buy apples."
Compressed:  "boy market apples"
Reconstructed: "The boy went to the market to buy apples."
```

The model **learns** how to fill in `"The"`, `"went to the"`, `"to buy"` — entirely from training data.

---

## 🏗️ Architecture

```
Sentence
  → Semantic Compression (POS filtering + dependency centrality scoring)
  → Sparse Representation (flat keywords OR serialized graph triples)
  → Neural Reconstruction (T5-small seq2seq transformer)
  → Validation (BLEU / ROUGE / BERTScore / Cosine Similarity)
  → Compression vs. Meaning Analysis
```

### Compression Levels

| Level | What's Kept | Example Input | Example Output |
|-------|------------|---------------|----------------|
| **Mild** | Nouns, Verbs, Adj, Adv, Pronouns | `"boy went market buy apples"` | High fidelity reconstruction |
| **Medium** | Nouns, Verbs, Adjectives | `"boy market apples"` | Good semantic preservation |
| **Aggressive** | Top 2-3 centrality-scored nodes | `"boy apples"` | Lossy but still meaningful |

---

## 📁 Project Structure

```
semantic/
├── semantic_skeleton_reconstruction.ipynb   # Complete Colab-ready notebook
├── verify_system.py                         # Local verification test script
├── README.md
├── src/
│   ├── dataset.py           # Automated dataset generation (AG News + fallback corpus)
│   ├── compression.py       # Semantic compression engine & NetworkX graph builder
│   ├── reconstruction.py    # T5-small seq2seq training & inference pipeline
│   ├── evaluation.py        # BLEU, ROUGE, BERTScore, cosine similarity metrics
│   ├── experiments.py       # Automated research experiment runner (4 experiments)
│   └── visualization.py     # Semantic graph & pipeline visualizations
├── test_plots/              # Generated visualization outputs
├── test_experiments/        # Experiment CSV results & plots
└── test_results/            # Saved model checkpoints
```

---

## 🚀 Quick Start

### Run on Google Colab (Recommended — Free GPU)

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `semantic_skeleton_reconstruction.ipynb`
3. Go to **Runtime → Change runtime type → T4 GPU**
4. **Run All Cells** — everything installs and runs automatically

### Run Locally

```bash
# Install dependencies
pip install spacy networkx matplotlib sentence-transformers transformers datasets rouge-score pandas scikit-learn seaborn
python -m spacy download en_core_web_sm

# Run the verification pipeline
python verify_system.py
```

---

## 🔬 Research Experiments

The system runs four automated experiments:

### Experiment 1: Compression Level vs. Meaning Preservation
Evaluates how BLEU, ROUGE, and semantic similarity degrade as compression increases from Mild → Medium → Aggressive.

### Experiment 2: POS Importance Analysis
Tests reconstruction quality when specific parts of speech are systematically removed (omit nouns, omit verbs, omit modifiers).

### Experiment 3: Graph Structure vs. Flat Sequences
Compares reconstruction accuracy when the model receives flat keyword sequences (`"boy market apples"`) versus serialized dependency graph triples (`"boy nsubj went ; apples dobj buy"`).

### Experiment 4: Centrality-Weighted vs. Rule-Based Selection
Compares POS-based keyword filtering against graph-centrality-weighted word selection for semantic anchor extraction.

---

## 📊 Sample Results

Results from local CPU verification (1 epoch, 10 samples):

| Compression | Ratio | BLEU-4 | SBERT Similarity | Information Loss |
|------------|-------|--------|------------------|-----------------|
| Mild       | 0.69  | 0.1749 | 0.8599           | 0.1401          |
| Medium     | 0.62  | 0.1321 | 0.8011           | 0.1989          |
| Aggressive | 0.17  | 0.0037 | 0.2488           | 0.7512          |

> **Note:** These results improve significantly with more training data and epochs on GPU. The notebook defaults to 500 samples and 5 epochs.

---

## 🧪 Custom Sentence Testing

The notebook includes an interactive testing section (Phase 9) where you can:

**Batch test** — edit the list and run:
```python
custom_sentences = [
    "The cat sat on the doormat.",
    "Artificial intelligence is transforming the world.",
]
```

**Interactive input** — enter any sentence in real time via a text prompt in Colab.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language Parsing | SpaCy (`en_core_web_sm`) |
| Graph Construction | NetworkX (directed graphs with centrality scoring) |
| Deep Learning | PyTorch + HuggingFace Transformers (`t5-small`) |
| Semantic Similarity | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Evaluation Metrics | NLTK (BLEU), rouge-score (ROUGE), cosine similarity |
| Dataset Source | HuggingFace `datasets` (AG News) + built-in fallback corpus |
| Visualization | Matplotlib, Seaborn, NetworkX spring-layout graphs |

---

## 🔮 Future Directions

- **Graph Neural Networks** — Replace graph serialization with GCN/GAT learned embeddings
- **Variational Bottleneck** — VAE latent space for smooth semantic interpolation
- **Multilingual Reconstruction** — Universal semantic graphs reconstructed into any target language
- **Adaptive RL Compression** — Reinforcement learning agent that learns optimal compression ratios
- **Learned Graph Embeddings** — End-to-end differentiable graph-to-sequence models

---

## 📄 License

This project is open source and available for research and educational purposes.

---

## 👤 Author

Built as a research-grade AI/ML/DL semantic reconstruction system exploring the boundaries of language compression and neural reconstruction.
