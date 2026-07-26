"""
Species classification module using CNN with transfer learning.
Based on EfficientNet and ResNet architectures.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, Tuple, Optional, List
import numpy as np
from pathlib import Path

from ..utils import get_logger, get_config

logger = get_logger(__name__)


class SpeciesClassifier(nn.Module):
    """
    Species classification model using transfer learning.
    Supports multiple backbone architectures.
    """
    
    def __init__(
        self,
        num_classes: int,
        backbone: str = 'efficientnet_v2_s',
        pretrained: bool = True,
        freeze_layers: int = 10,
        dropout: float = 0.3
    ):
        """
        Initialize species classifier.
        
        Args:
            num_classes: Number of species classes
            backbone: Backbone architecture (efficientnet_v2_s, resnet50, etc.)
            pretrained: Use ImageNet pretrained weights
            freeze_layers: Number of layers to freeze
            dropout: Dropout probability
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        # Load backbone
        if backbone == 'efficientnet_v2_s':
            self.backbone = models.efficientnet_v2_s(pretrained=pretrained)
            in_features = self.backbone.classifier[1].in_features
            # Replace classifier
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        
        elif backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            in_features = self.backbone.fc.in_features
            # Replace final layer
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        
        elif backbone == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
            
        elif backbone == 'efficientnet_b4':
            self.backbone = models.efficientnet_b4(pretrained=pretrained)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.4),
                nn.Linear(in_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(512, num_classes)
            )
        
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Freeze early layers for transfer learning
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)
        
        logger.info(f"Classifier initialized: {backbone}, {num_classes} classes")
    
    def _freeze_layers(self, num_layers: int):
        """Freeze early layers for transfer learning."""
        layers = list(self.backbone.children())
        for layer in layers[:num_layers]:
            for param in layer.parameters():
                param.requires_grad = False
        logger.info(f"Frozen {num_layers} layers")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Logits (B, num_classes)
        """
        return self.backbone(x)
    
    def predict(
        self,
        x: torch.Tensor,
        return_probabilities: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict classes with confidence scores.
        
        Args:
            x: Input tensor (B, C, H, W)
            return_probabilities: Return softmax probabilities
            
        Returns:
            Tuple of (class_ids, confidences)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            
            if return_probabilities:
                probs = torch.softmax(logits, dim=1)
                confidences, class_ids = torch.max(probs, dim=1)
            else:
                confidences, class_ids = torch.max(logits, dim=1)
        
        return class_ids, confidences
    
    def get_top_k_predictions(
        self,
        x: torch.Tensor,
        k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get top-k predictions.
        
        Args:
            x: Input tensor (B, C, H, W)
            k: Number of top predictions
            
        Returns:
            Tuple of (top_k_class_ids, top_k_confidences)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            top_k_probs, top_k_ids = torch.topk(probs, k, dim=1)
        
        return top_k_ids, top_k_probs


class SpeciesClassificationPipeline:
    """
    Complete pipeline for species classification.
    Handles preprocessing, inference, and post-processing.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        class_names: Optional[List[str]] = None,
        device: str = 'cuda',
        num_classes: int = 20,
        backbone: str = 'efficientnet_v2_s'
    ):
        """
        Initialize classification pipeline.
        
        Args:
            model_path: Path to trained model weights
            class_names: List of class names
            device: 'cuda' or 'cpu'
            num_classes: Number of classes (if loading from scratch)
            backbone: Backbone architecture
        """
        # Determine device
        if device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA not available, using CPU")
            device = 'cpu'
        
        self.device = torch.device(device)
        
        # Initialize class_names before load_model so it can be overwritten
        self.class_names = class_names
        
        # Initialize model
        self.model = SpeciesClassifier(
            num_classes=num_classes,
            backbone=backbone
        )
        
        # Load weights if provided (may set self.class_names from checkpoint)
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Class names — only use fallback if neither parameter nor checkpoint provided names
        if not self.class_names:
            self.class_names = [f"Class_{i}" for i in range(num_classes)]
            logger.warning(f"No class names found — using generic Class_0..Class_{num_classes-1}")
        
        logger.info(f"Classification pipeline ready on {device} with {len(self.class_names)} classes")
    
    @classmethod
    def from_config(cls, config_path: str = 'model_config'):
        """Create pipeline from configuration, auto-discovering model weights."""
        config = get_config()
        cls_config = config.get(config_path, 'classification')
        
        # Auto-discover trained model path
        model_path = cls_config.get('model_path', None)
        if not model_path or not Path(model_path).exists():
            # Search for best available checkpoint
            candidates = [
                Path('data/models/expanded_classifier_best.pt'),
                Path('data/models/wildlife_classifier_best.pt'),
                Path('data/models/best_classifier.pt'),
                Path('data/models/advanced/best_ensemble.pth'),
            ]
            for candidate in candidates:
                if candidate.exists():
                    model_path = str(candidate)
                    logger.info(f"Auto-discovered model: {model_path}")
                    break
        
        return cls(
            model_path=model_path,
            num_classes=cls_config['num_classes'],
            backbone=cls_config['backbone'],
            device=config.get(config_path, 'detection', 'device')
        )
    
    def load_model(self, model_path: str):
        """Load model weights and embedded class names."""
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            # Support loading specific classes from the checkpoint if present
            if 'classes' in checkpoint:
                self.class_names = checkpoint['classes']
                logger.info(f"Loaded {len(self.class_names)} class names from checkpoint")
            elif 'class_names' in checkpoint:
                self.class_names = checkpoint['class_names']
                logger.info(f"Loaded {len(self.class_names)} class names from checkpoint")
        else:
            state_dict = checkpoint
            
        # Fix key mismatches if the loaded state dict is from `train_expanded_classifier.py`
        # which trains the model without wrapping it in a `backbone` module.
        mapped_state_dict = {}
        for k, v in state_dict.items():
            if not k.startswith("backbone.") and not k.startswith("model."):
                mapped_state_dict[f"backbone.{k}"] = v
            elif k.startswith("model.backbone."):
                # In case it was wrapped in `SpeciesClassifier` itself during saving
                mapped_state_dict[k.replace("model.", "")] = v
            else:
                mapped_state_dict[k] = v
                
        self.model.load_state_dict(mapped_state_dict, strict=False)
        
        logger.info(f"Model loaded from {model_path}")
    
    def save_model(self, save_path: str, include_optimizer: bool = False):
        """Save model weights."""
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'class_names': self.class_names,
            'num_classes': self.model.num_classes,
            'backbone': self.model.backbone_name
        }
        
        torch.save(save_dict, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for classification.
        
        Args:
            image: Input image (H, W, C) in RGB format, normalized
            
        Returns:
            Preprocessed tensor (1, C, H, W)
        """
        # Convert to tensor
        if len(image.shape) == 3:
            # Add batch dimension
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        else:
            image_tensor = torch.from_numpy(image)
        
        image_tensor = image_tensor.float().to(self.device)
        
        return image_tensor
    
    def classify(
        self,
        image: np.ndarray,
        top_k: int = 1
    ) -> List[Dict]:
        """
        Classify species in image.
        
        Args:
            image: Image tensor or numpy array
            top_k: Number of top predictions to return
            
        Returns:
            List of dictionaries with class_name, class_id, confidence
        """
        # Preprocess if numpy array
        if isinstance(image, np.ndarray):
            image = self.preprocess(image)
        
        # Get top-k predictions
        top_k_ids, top_k_probs = self.model.get_top_k_predictions(image, k=top_k)
        
        # Convert to list of results
        results = []
        for i in range(top_k):
            class_id = int(top_k_ids[0, i])
            confidence = float(top_k_probs[0, i])
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class_{class_id}"
            
            results.append({
                'class_name': class_name,
                'class_id': class_id,
                'confidence': confidence
            })
        
        return results
    
    def batch_classify(
        self,
        images: List[np.ndarray],
        top_k: int = 1
    ) -> List[List[Dict]]:
        """
        Classify batch of images.
        
        Args:
            images: List of images
            top_k: Number of top predictions per image
            
        Returns:
            List of prediction lists
        """
        # Preprocess all images
        image_tensors = [self.preprocess(img) for img in images]
        batch_tensor = torch.cat(image_tensors, dim=0)
        
        # Get predictions
        top_k_ids, top_k_probs = self.model.get_top_k_predictions(batch_tensor, k=top_k)
        
        # Convert to results
        all_results = []
        for b in range(len(images)):
            batch_results = []
            for i in range(top_k):
                class_id = int(top_k_ids[b, i])
                confidence = float(top_k_probs[b, i])
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class_{class_id}"
                
                batch_results.append({
                    'class_name': class_name,
                    'class_id': class_id,
                    'confidence': confidence
                })
            all_results.append(batch_results)
        
        return all_results
    
    def update_class_names(self, class_names: List[str]):
        """Update class names mapping."""
        self.class_names = class_names
        logger.info(f"Updated class names: {len(class_names)} classes")


if __name__ == "__main__":
    # Test classifier
    logger.info("Testing Species Classifier")
    
    # Create classifier
    classifier = SpeciesClassificationPipeline(
        num_classes=5,
        backbone='efficientnet_v2_s',
        device='cpu'
    )
    
    # Update class names
    classifier.update_class_names(['Deer', 'Fox', 'Bear', 'Wolf', 'Elk'])
    
    # Create dummy image
    dummy_image = np.random.randn(224, 224, 3).astype(np.float32)
    
    # Classify
    results = classifier.classify(dummy_image, top_k=3)
    
    print("\nTop-3 Predictions:")
    for i, result in enumerate(results, 1):
        print(f"  {i}. {result['class_name']}: {result['confidence']:.3f}")
    
    logger.info("Classifier test completed")
