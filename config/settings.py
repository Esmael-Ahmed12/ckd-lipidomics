"""
Advanced configuration for CKD Lipidomics Project
"""

import os
from dataclasses import dataclass
from typing import Optional, List
import yaml

@dataclass
class DataConfig:
    """Data configuration"""
    data_path: str = "data/ST000816.csv"
    metadata_path: str = "data/ST000816_metadata.csv"
    missing_threshold: float = 0.20
    knn_neighbors: int = 5
    test_size: float = 0.30
    validation_size: float = 0.20
    random_seed: int = 42

@dataclass
class ModelConfig:
    """Model configuration"""
    # Architecture
    hidden_layers: List[int] = (64, 32, 16)
    activation: str = "relu"
    dropout_rate: float = 0.3
    l2_regularization: float = 0.01
    use_attention: bool = True
    attention_heads: int = 4
    use_skip_connections: bool = True
    
    # Training
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    early_stopping_patience: int = 10
    gradient_clip_norm: float = 1.0
    
    # Optimization
    optimizer: str = "adam"
    scheduler: str = "cosine_annealing"
    warmup_epochs: int = 5
    
    # Mixed precision
    use_amp: bool = True
    
    # Ensemble
    ensemble_models: List[str] = ("nam", "xgboost", "random_forest")
    ensemble_weights: Optional[List[float]] = None

@dataclass
class InterpretabilityConfig:
    """Interpretability configuration"""
    shap_samples: int = 100
    lime_samples: int = 1000
    integrated_gradients_steps: int = 50
    effect_curve_points: int = 100
    n_top_features: int = 15
    fdr_alpha: float = 0.05

@dataclass
class LoggingConfig:
    """Logging configuration"""
    log_level: str = "INFO"
    log_file: str = "logs/ckd_lipidomics.log"
    experiment_name: str = "ckd_nam_advanced"
    mlflow_tracking_uri: Optional[str] = None
    tensorboard_dir: str = "runs"

class Config:
    """Master configuration"""
    def __init__(self, config_path: Optional[str] = None):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.interpretability = InterpretabilityConfig()
        self.logging = LoggingConfig()
        
        if config_path and os.path.exists(config_path):
            self._load_from_yaml(config_path)
        
        self._create_directories()
    
    def _load_from_yaml(self, path: str):
        """Load configuration from YAML file"""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        for section, values in config_dict.items():
            if hasattr(self, section):
                for key, value in values.items():
                    if hasattr(getattr(self, section), key):
                        setattr(getattr(self, section), key, value)
    
    def _create_directories(self):
        """Create necessary directories"""
        dirs = ['data', 'logs', 'runs', 'results', 'results/figures', 'results/tables']
        for d in dirs:
            os.makedirs(d, exist_ok=True)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary"""
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'interpretability': self.interpretability.__dict__,
            'logging': self.logging.__dict__
        }

# Global configuration instance
CONFIG = Config()