"""
Advanced trainer with mixed precision and gradient clipping
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class AdvancedNAMTrainer:
    """Advanced trainer with mixed precision, gradient clipping, and early stopping"""
    
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 100,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        use_amp: bool = True,
        gradient_clip_norm: float = 1.0,
        early_stopping_patience: int = 10
    ):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_amp = use_amp
        self.gradient_clip_norm = gradient_clip_norm
        self.early_stopping_patience = early_stopping_patience
        
        self.model.to(device)
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        self.criterion = nn.BCEWithLogitsLoss()
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device == 'cuda')
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    def train_epoch(self, dataloader, is_training: bool = True):
        self.model.train() if is_training else self.model.eval()
        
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
                
                self.scaler.scale(loss).backward()
                
                if self.gradient_clip_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.no_grad():
                    y_pred = self.model(X_batch)
                    loss = self.criterion(y_pred, y_batch)
            
            total_loss += loss.item()
            pred_labels = (y_pred > 0.5).float()
            correct += (pred_labels == y_batch).sum().item()
            total += y_batch.size(0)
        
        return total_loss / len(dataloader), correct / total
    
    def fit(self, train_loader, val_loader):
        print("\n" + "=" * 60)
        print("🚀 ADVANCED NAM TRAINING")
        print("=" * 60)
        print(f"   Device: {self.device}")
        print(f"   Batch size: {self.batch_size}")
        print(f"   Epochs: {self.epochs}")
        print(f"   Mixed precision: {self.use_amp}")
        print("=" * 60)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(train_loader, is_training=True)
            val_loss, val_acc = self.train_epoch(val_loader, is_training=False)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1}/{self.epochs} | "
                      f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    print(f"⏹️  Early stopping at epoch {epoch+1}")
                    break
        
        if best_model_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
        
        print(f"✅ Training complete. Best val loss: {best_val_loss:.4f}")
        print("=" * 60)
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            predictions = self.model(X_tensor)
        return predictions.cpu().numpy().flatten()