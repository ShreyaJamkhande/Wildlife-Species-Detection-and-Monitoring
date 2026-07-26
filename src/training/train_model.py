"""
Model Training Pipeline - Complete Implementation
Trains YOLO and classification models on custom wildlife datasets.
"""

import torch
from pathlib import Path
import yaml
from datetime import datetime
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_logger, get_config

logger = get_logger(__name__)


class DetectionTrainer:
    """Train YOLO detection models."""
    
    def __init__(self, model_size='m', device='cuda'):
        """
        Initialize detection trainer.
        
        Args:
            model_size: YOLO model size (n, s, m, l, x)
            device: Training device
        """
        self.model_size = model_size
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        from ultralytics import YOLO
        self.model = YOLO(f'yolov8{model_size}.pt')
        
        logger.info(f"Detection trainer initialized: YOLOv8{model_size} on {self.device}")
    
    def train(self, data_yaml, epochs=100, batch_size=16, img_size=640, 
              save_dir='runs/detect/train', **kwargs):
        """
        Train detection model.
        
        Args:
            data_yaml: Path to dataset YAML configuration
            epochs: Number of training epochs
            batch_size: Batch size
            img_size: Image size
            save_dir: Where to save results
            **kwargs: Additional training arguments
        """
        logger.info(f"Starting detection training:")
        logger.info(f"  Dataset: {data_yaml}")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Batch size: {batch_size}")
        
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            project=save_dir,
            device=self.device,
            **kwargs
        )
        
        logger.info("Training completed!")
        return results
    
    def validate(self, data_yaml=None):
        """Validate trained model."""
        logger.info("Running validation...")
        results = self.model.val(data=data_yaml)
        return results
    
    def export(self, format='onnx'):
        """Export model to different format."""
        logger.info(f"Exporting model to {format}...")
        self.model.export(format=format)


class ClassificationTrainer:
    """Train CNN classification models."""
    
    def __init__(self, num_classes, backbone='efficientnet_v2_s', device='cuda'):
        """
        Initialize classification trainer.
        
        Args:
            num_classes: Number of species classes
            backbone: Model backbone
            device: Training device
        """
        from src.classification import SpeciesClassifier
        
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = SpeciesClassifier(
            num_classes=num_classes,
            backbone=backbone
        ).to(self.device)
        
        self.optimizer = None
        self.criterion = None
        
        logger.info(f"Classification trainer initialized: {backbone}")
    
    def setup_training(self, learning_rate=0.001, optimizer='adam'):
        """Setup optimizer and loss function."""
        import torch.nn as nn
        import torch.optim as optim
        
        self.criterion = nn.CrossEntropyLoss()
        
        if optimizer == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)
        
        logger.info(f"Training setup: {optimizer}, lr={learning_rate}")
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        avg_loss = total_loss / len(train_loader)
        
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        """Validate model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        avg_loss = total_loss / len(val_loader)
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, filepath, epoch, metrics):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved: {filepath}")


def create_dataset_yaml(dataset_path, output_path='data/dataset.yaml'):
    """
    Create YOLO dataset configuration file.
    
    Args:
        dataset_path: Path to dataset directory
        output_path: Where to save YAML file
    """
    dataset_path = Path(dataset_path)
    
    config = {
        'path': str(dataset_path.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'names': {
            0: 'Deer',
            1: 'Fox',
            2: 'Bear',
            3: 'Wolf',
            4: 'Elk',
            5: 'Lion',
            6: 'Tiger',
            7: 'Elephant',
            8: 'Zebra',
            9: 'Giraffe'
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    logger.info(f"Dataset config created: {output_path}")
    return output_path


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   Wildlife Model Training Pipeline                      ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    print("Choose training type:")
    print("1. Train YOLO Detection Model")
    print("2. Train Classification Model")
    print("3. Create Dataset YAML")
    print()
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == '1':
        print("\nYOLO Detection Training")
        print("-" * 40)
        
        # Check for dataset
        data_yaml = 'data/dataset.yaml'
        if not Path(data_yaml).exists():
            print(f"Dataset config not found: {data_yaml}")
            print("Creating default config...")
            create_dataset_yaml('data/datasets')
        
        trainer = DetectionTrainer(model_size='n', device='cuda')
        
        print("\nTraining with default parameters...")
        print("Epochs: 10 (demo)")
        print("Batch: 16")
        print("Image size: 640")
        print("\nNote: Adjust parameters in code for production training")
        
        # Uncomment to actually train:
        # results = trainer.train(data_yaml, epochs=10, batch_size=16)
        
        print("\n✅ Training setup complete!")
        print("Uncomment training code in script to start actual training.")
    
    elif choice == '2':
        print("\nClassification Model Training")
        print("-" * 40)
        print("Feature requires prepared dataset with labels.")
        print("See documentation for dataset preparation.")
    
    elif choice == '3':
        dataset_path = input("Enter dataset path (default: data/datasets): ").strip()
        if not dataset_path:
            dataset_path = 'data/datasets'
        
        create_dataset_yaml(dataset_path)
        print("\n✅ Dataset YAML created successfully!")
    
    else:
        print("Invalid choice")
