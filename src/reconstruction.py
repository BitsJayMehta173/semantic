import os
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from typing import List, Dict, Union, Any
import pandas as pd

class ReconstructionDataset(Dataset):
    def __init__(self, data: pd.DataFrame, tokenizer: Any, max_input_len: int = 128, max_target_len: int = 128, input_col: str = "medium"):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len
        self.input_col = input_col

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.data.iloc[idx]
        # Text-to-text format. T5 likes prefix triggers
        input_text = f"reconstruct: {row[self.input_col]}"
        target_text = row["original"]

        # Tokenize inputs
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Tokenize targets
        targets = self.tokenizer(
            target_text,
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = targets["input_ids"].squeeze(0)
        # HuggingFace standard: ignore padding tokens in loss calculation by setting them to -100
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels
        }

class SemanticReconstructor:
    def __init__(self, model_name: str = "t5-small", device: str = None):
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing SemanticReconstructor using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def train_model(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        input_col: str = "medium",
        output_dir: str = "./results",
        epochs: int = 5,
        batch_size: int = 8,
        lr: float = 5e-4,
        save_checkpoints: bool = True
    ) -> Any:
        """
        Trains the Seq2Seq Transformer model (T5/BART) on compressed semantics -> original sentence.
        Fully supports checkpoints, CPU/GPU training, and parameter logging.
        """
        print(f"Preparing datasets for training on column: '{input_col}'...")
        train_dataset = ReconstructionDataset(train_df, self.tokenizer, input_col=input_col)
        val_dataset = ReconstructionDataset(val_df, self.tokenizer, input_col=input_col)

        # Use DataCollatorForSeq2Seq to dynamically pad inputs/targets
        data_collator = DataCollatorForSeq2Seq(self.tokenizer, model=self.model)

        # Define training arguments
        try:
            training_args = Seq2SeqTrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                warmup_steps=50,
                weight_decay=0.01,
                learning_rate=lr,
                logging_dir=os.path.join(output_dir, "logs"),
                logging_steps=10,
                eval_strategy="epoch",
                save_strategy="epoch" if save_checkpoints else "no",
                load_best_model_at_end=True if save_checkpoints else False,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                predict_with_generate=True,
                fp16=(self.device == "cuda"), # Use FP16 training if running on GPU
                report_to="none" # Disable logging to WandB / MLflow to prevent API keys prompt
            )
        except TypeError:
            training_args = Seq2SeqTrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                warmup_steps=50,
                weight_decay=0.01,
                learning_rate=lr,
                logging_dir=os.path.join(output_dir, "logs"),
                logging_steps=10,
                evaluation_strategy="epoch",
                save_strategy="epoch" if save_checkpoints else "no",
                load_best_model_at_end=True if save_checkpoints else False,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                predict_with_generate=True,
                fp16=(self.device == "cuda"), # Use FP16 training if running on GPU
                report_to="none" # Disable logging to WandB / MLflow to prevent API keys prompt
            )

        try:
            trainer = Seq2SeqTrainer(
                model=self.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                data_collator=data_collator,
                processing_class=self.tokenizer
            )
        except TypeError:
            trainer = Seq2SeqTrainer(
                model=self.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                data_collator=data_collator,
                tokenizer=self.tokenizer
            )

        # Check if we should resume from the latest checkpoint
        checkpoint_dir = None
        if os.path.exists(output_dir) and save_checkpoints:
            checkpoints = [
                d for d in os.listdir(output_dir) 
                if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
            ]
            if checkpoints:
                # Sort by checkpoint step number
                checkpoints.sort(key=lambda x: int(x.split("-")[-1]))
                checkpoint_dir = os.path.join(output_dir, checkpoints[-1])
                print(f"Resuming training from checkpoint: {checkpoint_dir}")

        print("Starting deep learning training...")
        trainer.train(resume_from_checkpoint=checkpoint_dir)
        print("Training finished successfully.")

        # Save model and tokenizer to output directory
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Trained model saved to: {output_dir}")
        return trainer

    def reconstruct(self, sparse_semantic: str, max_length: int = 128) -> str:
        """
        Reconstructs natural language from a sparse semantic input text.
        Applies advanced decoding parameters (beam search, sampling) for optimal flow.
        """
        self.model.eval()
        input_text = f"reconstruct: {sparse_semantic}"
        
        # Tokenize input text and transfer to target device
        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=max_length).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_length,
                num_beams=4,              # Beam search with size 4 for natural flow
                early_stopping=True,
                no_repeat_ngram_size=2,
                length_penalty=1.0
            )
            
        reconstructed = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return reconstructed

    def save_model(self, path: str):
        """Saves current state of model and tokenizer."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model and tokenizer saved successfully to: {path}")

    def load_model(self, path: str):
        """Loads a model and tokenizer state."""
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device)
        print(f"Model and tokenizer loaded successfully from: {path}")
