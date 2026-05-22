import os
import shutil
import pandas as pd
from src.dataset import CompressionDatasetGenerator
from src.compression import SemanticCompressionEngine
from src.evaluation import SemanticEvaluator
from src.reconstruction import SemanticReconstructor
from src.experiments import ResearchExperimentRunner
from src.visualization import SemanticGraphVisualizer

def main():
    print("==================================================")
    print("STARTING SEMANTIC SKELETON SYSTEM LOCAL VERIFICATION")
    print("==================================================")

    # 1. Dataset Generation
    generator = CompressionDatasetGenerator()
    tiny_df = generator.generate_dataset(num_samples=10)
    print("\nSample Generated Training Pairs:")
    print(tiny_df[["original", "medium", "aggressive"]].head(2))

    # 2. Semantic Compression Engine
    engine = SemanticCompressionEngine()
    test_sent = "The clever student solved the difficult coding challenge before midnight."
    
    print(f"\nAnalyzing sentence: '{test_sent}'")
    analysis = engine.analyze_sentence(test_sent)
    print(f"Token analysis snippet (first 3): {analysis[:3]}")
    
    importance = engine.compute_node_importance(test_sent)
    print(f"Node importance weights: {dict(list(importance.items())[:5])}")
    
    G = engine.build_semantic_graph(test_sent)
    print(f"Semantic graph built with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    
    flat_serialization = engine.serialize_graph(G)
    print(f"Flat Graph Serialization: {flat_serialization[:150]}...")
    
    triples_serialization = engine.serialize_triples(G)
    print(f"Serialized Triples: {triples_serialization}")

    # 3. Model Training Verification (Dry Run)
    # Train a T5-small model for 1 epoch on the tiny dataset
    output_dir = "./test_results"
    # Ensure a fresh directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        
    print("\nInitializing SemanticReconstructor...")
    reconstructor = SemanticReconstructor(model_name="t5-small")
    
    # Split tiny dataset
    train_df = tiny_df.head(8)
    val_df = tiny_df.tail(2)
    
    print("\nStarting model training dry-run (1 epoch)...")
    reconstructor.train_model(
        train_df=train_df,
        val_df=val_df,
        input_col="medium",
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        lr=5e-4,
        save_checkpoints=False
    )
    
    # 4. Inference & Evaluation Verification
    print("\nTesting inference on trained model...")
    test_compressed = "clever student solved coding challenge"
    reconstructed_text = reconstructor.reconstruct(test_compressed)
    print(f"Input: {test_compressed}")
    print(f"Output: {reconstructed_text}")
    
    print("\nRunning Semantic Evaluator...")
    evaluator = SemanticEvaluator()
    metrics = evaluator.evaluate_sentence(test_sent, test_compressed, reconstructed_text)
    print(f"Evaluated Metrics: {metrics}")

    # 5. Visualizations Verification
    print("\nTesting semantic graph plotting...")
    os.makedirs("./test_plots", exist_ok=True)
    SemanticGraphVisualizer.plot_semantic_graph(
        G, 
        title="Test Semantic Mind Map", 
        save_path="./test_plots/test_semantic_graph.png"
    )
    
    print("Testing pipeline plotting...")
    SemanticGraphVisualizer.plot_reconstruction_pipeline(
        original=test_sent,
        G=G,
        reconstructed=reconstructed_text,
        similarity=metrics["semantic_similarity"],
        save_path="./test_plots/test_pipeline.png"
    )

    # 6. Experiments Verification (Dry Run)
    print("\nTesting Experiment Runner...")
    runner = ResearchExperimentRunner(output_dir="./test_experiments")
    
    # Run a quick sub-experiment
    runner.run_compression_levels_experiment(reconstructor, tiny_df)
    
    print("\n==================================================")
    print("VERIFICATION COMPLETED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    main()
