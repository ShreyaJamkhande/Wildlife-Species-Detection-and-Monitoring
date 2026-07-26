import os
import sys
from pathlib import Path
import numpy as np

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.classification.classifier import SpeciesClassificationPipeline

def test_pipeline():
    print("Testing SpeciesClassificationPipeline with updated config")
    
    # Check if checkpoint exists
    best_path = project_root / "data" / "models" / "expanded_classifier_best.pt"
    if not best_path.exists():
        print(f"  [WARN] Checkpoint not found at {best_path}. Model will be untrained.")
        model_path = None
    else:
        print(f"  Found checkpoint at {best_path}")
        model_path = str(best_path)
    
    # Initialize pipeline
    classifier = SpeciesClassificationPipeline.from_config()
    
    if model_path:
        classifier.load_model(model_path)
        
    print(f"\nModel initialized:")
    print(f"  Backbone: {classifier.model.backbone_name}")
    print(f"  Num Classes: {classifier.model.num_classes}")
    print(f"  Loaded Class Names: {len(classifier.class_names)}")
    if len(classifier.class_names) > 0:
        print(f"  First 5 classes: {classifier.class_names[:5]}")
        print(f"  Last 5 classes: {classifier.class_names[-5:]}")
        
    # Test inference
    print("\nTesting inference with dummy image...")
    dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    results = classifier.classify(dummy_image, top_k=3)
    
    print("\nTop-3 Predictions:")
    for i, result in enumerate(results, 1):
        print(f"  {i}. {result['class_name']} (ID: {result['class_id']}): {result['confidence']:.3f}")
        
    print("\nIntegration test passed!")

if __name__ == "__main__":
    test_pipeline()
