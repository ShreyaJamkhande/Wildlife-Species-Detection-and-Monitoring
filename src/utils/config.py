"""
Utility functions for loading and managing configuration files.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration manager for the wildlife monitoring system."""
    
    def __init__(self, config_dir: str = "configs"):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self._configs = {}
        
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """
        Load a configuration file.
        
        Args:
            config_name: Name of config file (without .yaml extension)
            
        Returns:
            Dictionary containing configuration
        """
        if config_name in self._configs:
            return self._configs[config_name]
        
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self._configs[config_name] = config
        return config
    
    def get(self, config_name: str, *keys, default=None) -> Any:
        """
        Get a specific value from configuration using dot notation.
        
        Args:
            config_name: Name of config file
            *keys: Sequence of keys to traverse (e.g., 'detection', 'model_type')
            default: Default value if key not found
            
        Returns:
            Configuration value
            
        Example:
            >>> config = Config()
            >>> config.get('model_config', 'detection', 'model_type')
            'yolov8'
        """
        config = self.load_config(config_name)
        
        value = config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def update_config(self, config_name: str, updates: Dict[str, Any]):
        """
        Update configuration values and save to file.
        
        Args:
            config_name: Name of config file
            updates: Dictionary of updates to apply
        """
        config = self.load_config(config_name)
        config.update(updates)
        
        config_path = self.config_dir / f"{config_name}.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        self._configs[config_name] = config
    
    def reload(self, config_name: str = None):
        """
        Reload configuration from disk.
        
        Args:
            config_name: Specific config to reload, or None to reload all
        """
        if config_name:
            if config_name in self._configs:
                del self._configs[config_name]
        else:
            self._configs.clear()


# Global configuration instance
_global_config = None


def get_config() -> Config:
    """Get global configuration instance."""
    global _global_config
    if _global_config is None:
        # Determine config directory relative to project root
        config_dir = Path(__file__).parent.parent.parent / "configs"
        _global_config = Config(config_dir)
    return _global_config


def load_model_config() -> Dict[str, Any]:
    """Convenience function to load model configuration."""
    return get_config().load_config('model_config')


def load_training_config() -> Dict[str, Any]:
    """Convenience function to load training configuration."""
    return get_config().load_config('training_config')


if __name__ == "__main__":
    # Test configuration loading
    config = get_config()
    
    print("Model Configuration:")
    model_cfg = load_model_config()
    print(f"  Detection Model: {model_cfg['detection']['model_type']}")
    print(f"  Model Size: {model_cfg['detection']['model_size']}")
    print(f"  Device: {model_cfg['detection']['device']}")
    
    print("\nTraining Configuration:")
    train_cfg = load_training_config()
    print(f"  Batch Size: {train_cfg['training']['batch_size']}")
    print(f"  Learning Rate: {train_cfg['training']['learning_rate']}")
    print(f"  Epochs: {train_cfg['training']['epochs']}")
    
    print("\nUsing get() method:")
    print(f"  Confidence Threshold: {config.get('model_config', 'detection', 'confidence_threshold')}")
