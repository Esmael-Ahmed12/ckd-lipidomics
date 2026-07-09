"""
Advanced Neural Additive Model with Attention Mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional

class FeatureNetwork(nn.Module):
    """
    Feature-specific neural network with skip connections
    """
    def __init__(self, hidden_layers: List[int], dropout_rate: float = 0.3, use_skip: bool = True):
        super().__init__()
        self.use_skip = use_skip
        self.hidden_layers = hidden_layers
        
        layers = []
        prev_size = 1
        
        for i, size in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_size, size))
            layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_size = size
        
        self.layers = nn.ModuleList(layers)
        
        # Output layer
        self.output = nn.Linear(prev_size, 1)
        
        # Skip connection for gradients
        if use_skip and len(hidden_layers) > 1:
            self.skip = nn.Linear(1, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, 1)
        identity = x
        
        for layer in self.layers:
            if isinstance(layer, (nn.BatchNorm1d, nn.Dropout)):
                x = layer(x)
            else:
                x = layer(x)
        
        out = self.output(x)
        
        if self.use_skip:
            out = out + self.skip(identity)
        
        return out


class MultiHeadAttention(nn.Module):
    """
    Self-attention mechanism for feature interactions
    """
    def __init__(self, n_features: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.n_heads = n_heads
        self.head_dim = n_features // n_heads
        assert n_features % n_heads == 0, "n_features must be divisible by n_heads"
        
        self.query = nn.Linear(n_features, n_features)
        self.key = nn.Linear(n_features, n_features)
        self.value = nn.Linear(n_features, n_features)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(n_features, n_features)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, n_features)
        batch_size, n_features = x.shape
        
        # Linear projections
        Q = self.query(x).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, n_features)
        attn_output = attn_output.sum(dim=1)  # (batch_size, n_features)
        
        return self.out(attn_output)


class AttentionNeuralAdditiveModel(nn.Module):
    """
    Advanced NAM with attention mechanism for feature interactions
    
    Model: y_hat = Σ(attention_i × f_i(x_i)) + bias
    """
    
    def __init__(
        self,
        n_features: int,
        hidden_layers: List[int] = (64, 32, 16),
        dropout_rate: float = 0.3,
        l2_reg: float = 0.01,
        use_attention: bool = True,
        attention_heads: int = 4,
        use_skip: bool = True,
        use_batch_norm: bool = True
    ):
        super().__init__()
        
        self.n_features = n_features
        self.use_attention = use_attention
        self.l2_reg = l2_reg
        
        # Feature networks
        self.feature_nns = nn.ModuleList([
            FeatureNetwork(hidden_layers, dropout_rate, use_skip)
            for _ in range(n_features)
        ])
        
        # Attention mechanism
        if use_attention:
            self.attention = MultiHeadAttention(n_features, attention_heads, dropout_rate)
        
        # Feature selection gate
        self.feature_gate = nn.Sequential(
            nn.Linear(n_features, n_features // 2),
            nn.ReLU(),
            nn.Linear(n_features // 2, n_features),
            nn.Sigmoid()
        )
        
        # Bias term
        self.bias = nn.Parameter(torch.zeros(1))
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, n_features)
        batch_size = x.size(0)
        
        # Compute feature contributions
        contributions = []
        for i, feature_nn in enumerate(self.feature_nns):
            feature = x[:, i].unsqueeze(1)
            contribution = feature_nn(feature)
            contributions.append(contribution)
        
        # Stack contributions: (batch_size, n_features)
        contributions = torch.cat(contributions, dim=1)
        
        # Apply attention
        if self.use_attention:
            attention_weights = self.attention(x)  # (batch_size, n_features)
            attention_weights = F.softmax(attention_weights, dim=1)
            contributions = contributions * attention_weights
        
        # Feature selection gate (sparsity)
        gate = self.feature_gate(x)
        contributions = contributions * gate
        
        # Sum contributions
        output = contributions.sum(dim=1, keepdim=True) + self.bias
        
        return torch.sigmoid(output)
    
    def get_feature_contributions(self, x: torch.Tensor) -> torch.Tensor:
        """Get individual feature contributions for interpretation"""
        batch_size = x.size(0)
        contributions = []
        
        for i, feature_nn in enumerate(self.feature_nns):
            feature = x[:, i].unsqueeze(1)
            contribution = feature_nn(feature)
            contributions.append(contribution)
        
        contributions = torch.cat(contributions, dim=1)
        
        if self.use_attention:
            attention_weights = self.attention(x)
            attention_weights = F.softmax(attention_weights, dim=1)
            contributions = contributions * attention_weights
        
        return contributions
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights for interpretation"""
        if self.use_attention:
            attention_weights = self.attention(x)
            return F.softmax(attention_weights, dim=1)
        return torch.ones(x.size(0), self.n_features) / self.n_features
    
    def get_feature_effect_curves(
        self, 
        X: np.ndarray, 
        n_points: int = 100
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Generate effect curves for each feature"""
        self.eval()
        X = torch.tensor(X, dtype=torch.float32)
        curves = {}
        
        for i in range(self.n_features):
            min_val = X[:, i].min().item()
            max_val = X[:, i].max().item()
            x_vals = np.linspace(min_val, max_val, n_points)
            
            # Create grid with varying feature i
            X_curve = torch.zeros((n_points, self.n_features))
            for j in range(self.n_features):
                if j == i:
                    X_curve[:, j] = torch.tensor(x_vals, dtype=torch.float32)
                else:
                    X_curve[:, j] = torch.median(X[:, j])
            
            with torch.no_grad():
                contributions = self.get_feature_contributions(X_curve)
                y_vals = contributions[:, i].numpy()
            
            curves[i] = (x_vals, y_vals)
        
        return curves
    
    def get_regularization_loss(self) -> torch.Tensor:
        """L2 regularization loss"""
        reg_loss = 0
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) > 1:
                reg_loss += torch.norm(param, p=2)
        return self.l2_reg * reg_loss


class AdvancedNAMTrainer:
    """
    Advanced trainer with mixed precision, gradient clipping, and learning rate scheduling
    """
    
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 100,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        use_amp: bool = True,
        gradient_clip_norm: float = 1.0,
        warmup_epochs: int = 5,
        early_stopping_patience: int = 10
    ):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_amp = use_amp
        self.gradient_clip_norm = gradient_clip_norm
        self.warmup_epochs = warmup_epochs
        self.early_stopping_patience = early_stopping_patience
        
        self.model.to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=learning_rate * 10,
            epochs=epochs,
            steps_per_epoch=1,
            pct_start=0.3
        )
        
        # Loss function with class weights
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device == 'cuda')
        
        # Metrics tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }
    
    def train_epoch(self, dataloader, is_training: bool = True):
        """Train or validate for one epoch"""
        if is_training:
            self.model.train()
        else:
            self.model.eval()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device).float().unsqueeze(1)
            
            if is_training:
                self.optimizer.zero_grad()
                
                with torch.cuda.amp.autocast(enabled=self.use_amp and self.device == 'cuda'):
                    y_pred = self.model(X_batch)
                    loss = self.criterion(y_pred, y_batch)
                    # Add regularization loss
                    if hasattr(self.model, 'get_regularization_loss'):
                        loss = loss + self.model.get_regularization_loss()
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.no_grad():
                    y_pred = self.model(X_batch)
                    loss = self.criterion(y_pred, y_batch)
            
            total_loss += loss.item()
            
            # Compute accuracy
            pred_labels = (y_pred > 0.5).float()
            correct += (pred_labels == y_batch).sum().item()
            total += y_batch.size(0)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def fit(self, train_loader, val_loader):
        """Full training loop with early stopping"""
        print("\n" + "=" * 70)
        print("🚀 ADVANCED NAM TRAINING")
        print("=" * 70)
        print(f"   Device: {self.device}")
        print(f"   Batch size: {self.batch_size}")
        print(f"   Epochs: {self.epochs}")
        print(f"   Mixed precision: {self.use_amp}")
        print("=" * 70)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.epochs):
            # Training
            train_loss, train_acc = self.train_epoch(train_loader, is_training=True)
            
            # Validation
            val_loss, val_acc = self.train_epoch(val_loader, is_training=False)
            
            # Update scheduler
            if hasattr(self, 'scheduler'):
                self.scheduler.step()
            
            # Track metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1}/{self.epochs} | "
                      f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
                      f"LR: {current_lr:.6f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    print(f"⏹️  Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        if best_model_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
        
        print(f"✅ Training complete. Best val loss: {best_val_loss:.4f}")
        print("=" * 70)
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy().flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities"""
        return self.predict(X)