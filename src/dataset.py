import pandas as pd
from datasets import load_dataset
import spacy
import spacy.cli
from typing import List, Dict, Tuple, Optional
import random

class CompressionDatasetGenerator:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            spacy.cli.download(spacy_model)
            self.nlp = spacy.load(spacy_model)

    def load_wikipedia_data(self, num_samples: int = 1000) -> List[str]:
        """
        Loads Wikipedia/Wikitext or a similar text corpus from HuggingFace,
        extracts individual clean sentences, and returns a list.
        """
        sentences = []
        try:
            # We use 'ag_news' or 'wikitext' train split as they are very reliable
            dataset = load_dataset("ag_news", split="train", trust_remote_code=True)
            # Randomly select samples to extract sentences
            indices = list(range(len(dataset)))
            random.seed(42)
            random.shuffle(indices)
            
            for idx in indices:
                if len(sentences) >= num_samples:
                    break
                text = dataset[idx]["text"]
                doc = self.nlp(text)
                for sent in doc.sents:
                    clean_sent = sent.text.strip().replace("\n", " ")
                    # Filter for reasonable sentence length (e.g., between 8 and 25 words)
                    words = clean_sent.split()
                    if 8 <= len(words) <= 25 and clean_sent.endswith((".", "?", "!")):
                        sentences.append(clean_sent)
                        if len(sentences) >= num_samples:
                            break
        except Exception as e:
            print(f"HuggingFace dataset download failed/timed out: {e}. Falling back to default corpus.")
            sentences = self.get_fallback_corpus(num_samples)
            
        return sentences[:num_samples]

    def get_fallback_corpus(self, num_samples: int) -> List[str]:
        """Provides a beautiful fallback dataset of diverse sentences if internet connection is down."""
        fallback_data = [
            "The dog chased the red ball across the green park.",
            "A young boy bought fresh apples from the local market.",
            "The mathematics teacher explained the complex theorem clearly today.",
            "A beautiful blue bird flew across the wide river yesterday.",
            "The professional chef cooked delicious Italian pasta in the kitchen.",
            "Scientists discovered water on a distant planet in another galaxy.",
            "The software engineer solved the critical database bug before midnight.",
            "An old man sat on the wooden bench watching the sunset.",
            "The bright moon shone brightly over the calm dark ocean.",
            "A clever student passed the difficult exam with perfect grades.",
            "Heavy rain poured down on the busy streets of New York.",
            "A young girl played a beautiful melody on the grand piano.",
            "The astronaut walked on the dusty surface of the moon.",
            "A fast train passed through the deep mountain tunnel quickly.",
            "The hospital doctor successfully performed a difficult surgery this morning.",
            "A playful kitten climbed up the tall oak tree in the backyard.",
            "The brave firefighter rescued the scared cat from the burning house.",
            "An experienced explorer found an ancient treasure in the deep cave.",
            "A professional photographer captured a stunning picture of the mountain peak.",
            "The master artist painted a beautiful portrait of the young queen.",
            "Warm sunlight melted the thick snow on the high peaks.",
            "A group of friends built a massive sandcastle on the sunny beach.",
            "The heavy truck carried heavy wooden logs along the narrow highway.",
            "A curious puppy barked at its own reflection in the mirror.",
            "The history museum displayed many interesting artifacts from ancient Egypt.",
            "A talented dancer performed on the bright stage with great grace.",
            "The wind blew dry autumn leaves across the empty playground.",
            "An elite athlete broke the world record in the running sprint.",
            "A peaceful waterfall cascaded down the mossy rock walls.",
            "The dark storm clouds rolled in from the northern mountains."
        ]
        # Duplicate to meet requested samples
        multiplied = fallback_data * (num_samples // len(fallback_data) + 1)
        random.seed(42)
        random.shuffle(multiplied)
        return multiplied[:num_samples]

    def compress_sentence(self, sentence: str, level: str = "medium") -> str:
        """
        Compresses a sentence based on the specified level:
        - mild: keeps NOUN, PROPN, VERB, ADJ, ADV, PRON
        - medium: keeps NOUN, PROPN, VERB, ADJ
        - aggressive: keeps only the core semantic backbone (NOUN, VERB, plus top PageRank/degree nodes)
        """
        doc = self.nlp(sentence)
        tokens = [t for t in doc if not t.is_punct and not t.is_space]
        
        if level == "mild":
            allowed_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON"}
            filtered = [t.text for t in tokens if t.pos_ in allowed_pos]
            return " ".join(filtered) if filtered else sentence
            
        elif level == "medium":
            allowed_pos = {"NOUN", "PROPN", "VERB", "ADJ"}
            filtered = [t.text for t in tokens if t.pos_ in allowed_pos]
            return " ".join(filtered) if filtered else sentence
            
        elif level == "aggressive":
            # Filter nouns and verbs, and score by dependency degree (centrality)
            # Find the root verb and nouns directly linked to it
            allowed_pos = {"NOUN", "PROPN", "VERB"}
            candidates = [t for t in tokens if t.pos_ in allowed_pos]
            
            # Simple centrality score: number of children in dependency tree + 1 if root
            scores = {}
            for t in candidates:
                degree = len(list(t.children))
                is_root = 1 if t.dep_ == "ROOT" else 0
                scores[t] = degree + is_root * 2
                
            # Sort and keep top 50% or maximum 3 tokens
            sorted_candidates = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
            keep_count = max(2, min(len(sorted_candidates), 3))
            selected_tokens = sorted_candidates[:keep_count]
            
            # Reorder them to match their original position in the sentence
            selected_tokens = sorted(selected_tokens, key=lambda x: x.i)
            filtered = [t.text for t in selected_tokens]
            return " ".join(filtered) if filtered else sentence
            
        else:
            raise ValueError(f"Unknown compression level: {level}")

    def generate_dataset(self, num_samples: int = 500) -> pd.DataFrame:
        """
        Generates a DataFrame containing original sentences alongside
        their mild, medium, and aggressive compressed counterparts.
        """
        print(f"Generating dataset with {num_samples} samples...")
        sentences = self.load_wikipedia_data(num_samples)
        
        data = []
        for sent in sentences:
            try:
                mild = self.compress_sentence(sent, "mild")
                medium = self.compress_sentence(sent, "medium")
                aggressive = self.compress_sentence(sent, "aggressive")
                data.append({
                    "original": sent,
                    "mild": mild,
                    "medium": medium,
                    "aggressive": aggressive
                })
            except Exception as e:
                # Skip erroneous sentences
                continue
                
        df = pd.DataFrame(data)
        print(f"Successfully generated dataset. Shape: {df.shape}")
        return df
