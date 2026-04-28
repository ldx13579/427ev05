import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Any
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import time


class EarlyStopping:
    VALID_MODES = {'max', 'min'}
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. "
                f"Valid modes are: {self.VALID_MODES}"
            )
        
        if mode == 'max':
            self.is_better = lambda score, best: score > best + min_delta
        else:
            self.is_better = lambda score, best: score < best - min_delta

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class DualMetricEarlyStopping:
    VALID_MODES = {'max', 'min'}
    
    def __init__(
        self,
        patience: int = 15,
        min_delta_acc: float = 0.0,
        min_delta_loss: float = 0.0,
        acc_mode: str = 'max',
        loss_mode: str = 'min',
        both_needed: bool = True
    ):
        self.patience = patience
        self.min_delta_acc = min_delta_acc
        self.min_delta_loss = min_delta_loss
        self.acc_mode = acc_mode
        self.loss_mode = loss_mode
        self.both_needed = both_needed
        
        self.counter_acc = 0
        self.counter_loss = 0
        self.best_acc = None
        self.best_loss = None
        self.early_stop = False
        
        if acc_mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid acc_mode '{acc_mode}'. "
                f"Valid modes are: {self.VALID_MODES}"
            )
        
        if loss_mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid loss_mode '{loss_mode}'. "
                f"Valid modes are: {self.VALID_MODES}"
            )
        
        if acc_mode == 'max':
            self.is_better_acc = lambda score, best: score > best + min_delta_acc
        else:
            self.is_better_acc = lambda score, best: score < best - min_delta_acc
        
        if loss_mode == 'max':
            self.is_better_loss = lambda score, best: score > best + min_delta_loss
        else:
            self.is_better_loss = lambda score, best: score < best - min_delta_loss

    def __call__(self, val_acc: float, val_loss: float) -> bool:
        acc_improved = False
        loss_improved = False
        
        if self.best_acc is None:
            self.best_acc = val_acc
            acc_improved = True
        else:
            if self.is_better_acc(val_acc, self.best_acc):
                self.best_acc = val_acc
                self.counter_acc = 0
                acc_improved = True
            else:
                self.counter_acc += 1
        
        if self.best_loss is None:
            self.best_loss = val_loss
            loss_improved = True
        else:
            if self.is_better_loss(val_loss, self.best_loss):
                self.best_loss = val_loss
                self.counter_loss = 0
                loss_improved = True
            else:
                self.counter_loss += 1
        
        if self.both_needed:
            if not acc_improved and not loss_improved:
                if self.counter_acc >= self.patience and self.counter_loss >= self.patience:
                    self.early_stop = True
        else:
            if not acc_improved or not loss_improved:
                if self.counter_acc >= self.patience or self.counter_loss >= self.patience:
                    self.early_stop = True
        
        return self.early_stop

    def reset(self):
        self.counter_acc = 0
        self.counter_loss = 0
        self.best_acc = None
        self.best_loss = None
        self.early_stop = False


class MetricsTracker:
    def __init__(self):
        self.metrics_history = {
            'train_loss': [],
            'train_acc': [],
            'train_f1': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'test_acc': [],
            'test_f1': [],
            'test_precision': [],
            'test_recall': [],
            'epoch_time': [],
            'message_stats': []
        }

    def update_epoch(
        self,
        train_loss: float,
        train_acc: float,
        train_f1: float,
        val_loss: float,
        val_acc: float,
        val_f1: float,
        epoch_time: float,
        message_stats: Optional[Dict] = None
    ):
        self.metrics_history['train_loss'].append(train_loss)
        self.metrics_history['train_acc'].append(train_acc)
        self.metrics_history['train_f1'].append(train_f1)
        self.metrics_history['val_loss'].append(val_loss)
        self.metrics_history['val_acc'].append(val_acc)
        self.metrics_history['val_f1'].append(val_f1)
        self.metrics_history['epoch_time'].append(epoch_time)
        
        if message_stats:
            self.metrics_history['message_stats'].append(message_stats)

    def update_test(
        self,
        test_acc: float,
        test_f1: float,
        test_precision: float,
        test_recall: float
    ):
        self.metrics_history['test_acc'].append(test_acc)
        self.metrics_history['test_f1'].append(test_f1)
        self.metrics_history['test_precision'].append(test_precision)
        self.metrics_history['test_recall'].append(test_recall)

    def get_summary(self) -> Dict:
        test_acc_list = self.metrics_history.get('test_acc', [])
        test_f1_list = self.metrics_history.get('test_f1', [])
        test_precision_list = self.metrics_history.get('test_precision', [])
        test_recall_list = self.metrics_history.get('test_recall', [])
        
        return {
            'best_val_acc': max(self.metrics_history['val_acc']) if self.metrics_history['val_acc'] else 0.0,
            'best_val_f1': max(self.metrics_history['val_f1']) if self.metrics_history['val_f1'] else 0.0,
            'avg_epoch_time': np.mean(self.metrics_history['epoch_time']) if self.metrics_history['epoch_time'] else 0.0,
            'total_epochs': len(self.metrics_history['epoch_time']),
            'test_acc': test_acc_list[-1] if test_acc_list else 0.0,
            'test_f1': test_f1_list[-1] if test_f1_list else 0.0,
            'test_precision': test_precision_list[-1] if test_precision_list else 0.0,
            'test_recall': test_recall_list[-1] if test_recall_list else 0.0
        }

    def get_full_history(self) -> Dict:
        return self.metrics_history


class GCNTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        patience: int = 15,
        early_stopping_mode: str = 'max',
        collect_message_stats: bool = True
    ):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.criterion = nn.CrossEntropyLoss()
        self.early_stopping = EarlyStopping(
            patience=patience, 
            mode=early_stopping_mode
        )
        self.metrics_tracker = MetricsTracker()
        self.collect_message_stats = collect_message_stats

    def train_epoch(
        self,
        data: Any,
        train_mask: torch.Tensor
    ) -> Tuple[float, float, float]:
        self.model.train()
        self.optimizer.zero_grad()
        
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_attr = data.edge_attr.to(self.device) if data.edge_attr is not None else None
        y = data.y.to(self.device)
        train_mask = train_mask.to(self.device)
        
        logits = self.model(x, edge_index, edge_attr, analyze_message=self.collect_message_stats)
        
        loss = self.criterion(logits[train_mask], y[train_mask])
        loss.backward()
        self.optimizer.step()
        
        train_preds = logits[train_mask].argmax(dim=1)
        train_labels = y[train_mask].cpu().numpy()
        train_preds_np = train_preds.cpu().numpy()
        
        train_acc = accuracy_score(train_labels, train_preds_np)
        train_f1 = f1_score(train_labels, train_preds_np, average='weighted')
        
        return loss.item(), train_acc, train_f1

    def validate(
        self,
        data: Any,
        val_mask: torch.Tensor
    ) -> Tuple[float, float, float]:
        self.model.eval()
        
        with torch.no_grad():
            x = data.x.to(self.device)
            edge_index = data.edge_index.to(self.device)
            edge_attr = data.edge_attr.to(self.device) if data.edge_attr is not None else None
            y = data.y.to(self.device)
            val_mask = val_mask.to(self.device)
            
            logits = self.model(x, edge_index, edge_attr, analyze_message=self.collect_message_stats)
            
            val_loss = self.criterion(logits[val_mask], y[val_mask]).item()
            
            val_preds = logits[val_mask].argmax(dim=1)
            val_labels = y[val_mask].cpu().numpy()
            val_preds_np = val_preds.cpu().numpy()
            
            val_acc = accuracy_score(val_labels, val_preds_np)
            val_f1 = f1_score(val_labels, val_preds_np, average='weighted')
        
        return val_loss, val_acc, val_f1

    def test(
        self,
        data: Any,
        test_mask: torch.Tensor
    ) -> Tuple[float, float, float, float]:
        self.model.eval()
        
        with torch.no_grad():
            x = data.x.to(self.device)
            edge_index = data.edge_index.to(self.device)
            edge_attr = data.edge_attr.to(self.device) if data.edge_attr is not None else None
            y = data.y.to(self.device)
            test_mask = test_mask.to(self.device)
            
            logits = self.model(x, edge_index, edge_attr, analyze_message=self.collect_message_stats)
            
            test_preds = logits[test_mask].argmax(dim=1)
            test_labels = y[test_mask].cpu().numpy()
            test_preds_np = test_preds.cpu().numpy()
            
            test_acc = accuracy_score(test_labels, test_preds_np)
            test_f1 = f1_score(test_labels, test_preds_np, average='weighted')
            test_precision = precision_score(test_labels, test_preds_np, average='weighted', zero_division=0)
            test_recall = recall_score(test_labels, test_preds_np, average='weighted', zero_division=0)
        
        return test_acc, test_f1, test_precision, test_recall

    def train(
        self,
        data: Any,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        test_mask: torch.Tensor,
        epochs: int = 100,
        verbose: bool = True
    ) -> Dict:
        if verbose:
            print(f"\nStarting training on {self.device}...")
            print(f"Model: {self.model}")
        
        best_val_acc = 0.0
        best_model_state = None
        
        for epoch in range(epochs):
            start_time = time.time()
            
            train_loss, train_acc, train_f1 = self.train_epoch(data, train_mask)
            val_loss, val_acc, val_f1 = self.validate(data, val_mask)
            
            epoch_time = time.time() - start_time
            
            message_stats = None
            if hasattr(self.model, 'get_message_stats'):
                message_stats = self.model.get_message_stats()
            
            self.metrics_tracker.update_epoch(
                train_loss=train_loss,
                train_acc=train_acc,
                train_f1=train_f1,
                val_loss=val_loss,
                val_acc=val_acc,
                val_f1=val_f1,
                epoch_time=epoch_time,
                message_stats=message_stats
            )
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                      f"Time: {epoch_time:.2f}s")
            
            if self.early_stopping(val_acc):
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                break
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        test_acc, test_f1, test_precision, test_recall = self.test(data, test_mask)
        self.metrics_tracker.update_test(test_acc, test_f1, test_precision, test_recall)
        
        if verbose:
            print(f"\nTest Results:")
            print(f"  Accuracy:  {test_acc:.4f}")
            print(f"  F1 Score:  {test_f1:.4f}")
            print(f"  Precision: {test_precision:.4f}")
            print(f"  Recall:    {test_recall:.4f}")
        
        return self.metrics_tracker.get_summary()

    def get_metrics_history(self) -> Dict:
        return self.metrics_tracker.get_full_history()


class NormalizationComparator:
    def __init__(
        self,
        normalizations: List[str] = ['symmetric', 'row', 'column', 'mean', 'sum']
    ):
        self.normalizations = normalizations
        self.results = {}

    def run_comparison(
        self,
        data: Any,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        test_mask: torch.Tensor,
        in_channels: int,
        hidden_channels: List[int],
        out_channels: int,
        epochs: int = 100,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        dropout: float = 0.5,
        early_stopping_mode: str = 'max',
        collect_message_stats: bool = True,
        device: Optional[torch.device] = None,
        verbose: bool = True
    ) -> Dict:
        from src.models.gcn_model import GCNBehaviorPredictor
        
        for norm in self.normalizations:
            if verbose:
                print(f"\n{'='*60}")
                print(f"Training with normalization: {norm}")
                print(f"{'='*60}")
            
            model = GCNBehaviorPredictor(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=out_channels,
                dropout=dropout,
                normalization=norm
            )
            
            trainer = GCNTrainer(
                model=model,
                device=device,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                early_stopping_mode=early_stopping_mode,
                collect_message_stats=collect_message_stats
            )
            
            summary = trainer.train(
                data=data,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                epochs=epochs,
                verbose=verbose
            )
            
            history = trainer.get_metrics_history()
            
            self.results[norm] = {
                'summary': summary,
                'history': history,
                'model': model
            }
        
        return self.results

    def get_comparison_summary(self) -> Dict:
        summary = {}
        
        for norm, result in self.results.items():
            summary[norm] = {
                'test_acc': result['summary']['test_acc'],
                'test_f1': result['summary']['test_f1'],
                'test_precision': result['summary']['test_precision'],
                'test_recall': result['summary']['test_recall'],
                'best_val_acc': result['summary']['best_val_acc'],
                'avg_epoch_time': result['summary']['avg_epoch_time'],
                'total_epochs': result['summary']['total_epochs']
            }
        
        return summary

    def get_message_passing_stats(self) -> Dict:
        stats = {}
        
        for norm, result in self.results.items():
            message_stats = result['history'].get('message_stats', [])
            if message_stats:
                last_stats = message_stats[-1]
                if norm in last_stats:
                    stats[norm] = last_stats[norm]
        
        return stats


class TemporalGCNTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        patience: int = 15,
        early_stopping_mode: str = 'max',
        collect_message_stats: bool = True
    ):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.criterion = nn.CrossEntropyLoss()
        self.early_stopping = EarlyStopping(
            patience=patience, 
            mode=early_stopping_mode
        )
        self.metrics_tracker = MetricsTracker()
        self.collect_message_stats = collect_message_stats

    def train_epoch(
        self,
        data_list: List[Any],
        train_mask: torch.Tensor
    ) -> Tuple[float, float, float]:
        self.model.train()
        self.optimizer.zero_grad()
        
        train_mask = train_mask.to(self.device)
        target_data = data_list[-1]
        y = target_data.y.to(self.device)
        
        logits = self.model(data_list, analyze_message=self.collect_message_stats)
        
        loss = self.criterion(logits[train_mask], y[train_mask])
        loss.backward()
        self.optimizer.step()
        
        train_preds = logits[train_mask].argmax(dim=1)
        train_labels = y[train_mask].cpu().numpy()
        train_preds_np = train_preds.cpu().numpy()
        
        train_acc = accuracy_score(train_labels, train_preds_np)
        train_f1 = f1_score(train_labels, train_preds_np, average='weighted')
        
        return loss.item(), train_acc, train_f1

    def validate(
        self,
        data_list: List[Any],
        val_mask: torch.Tensor
    ) -> Tuple[float, float, float]:
        self.model.eval()
        
        with torch.no_grad():
            val_mask = val_mask.to(self.device)
            target_data = data_list[-1]
            y = target_data.y.to(self.device)
            
            logits = self.model(data_list, analyze_message=self.collect_message_stats)
            
            val_loss = self.criterion(logits[val_mask], y[val_mask]).item()
            
            val_preds = logits[val_mask].argmax(dim=1)
            val_labels = y[val_mask].cpu().numpy()
            val_preds_np = val_preds.cpu().numpy()
            
            val_acc = accuracy_score(val_labels, val_preds_np)
            val_f1 = f1_score(val_labels, val_preds_np, average='weighted')
        
        return val_loss, val_acc, val_f1

    def test(
        self,
        data_list: List[Any],
        test_mask: torch.Tensor
    ) -> Tuple[float, float, float, float]:
        self.model.eval()
        
        with torch.no_grad():
            test_mask = test_mask.to(self.device)
            target_data = data_list[-1]
            y = target_data.y.to(self.device)
            
            logits = self.model(data_list, analyze_message=self.collect_message_stats)
            
            test_preds = logits[test_mask].argmax(dim=1)
            test_labels = y[test_mask].cpu().numpy()
            test_preds_np = test_preds.cpu().numpy()
            
            test_acc = accuracy_score(test_labels, test_preds_np)
            test_f1 = f1_score(test_labels, test_preds_np, average='weighted')
            test_precision = precision_score(test_labels, test_preds_np, average='weighted', zero_division=0)
            test_recall = recall_score(test_labels, test_preds_np, average='weighted', zero_division=0)
        
        return test_acc, test_f1, test_precision, test_recall

    def train(
        self,
        data_list: List[Any],
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        test_mask: torch.Tensor,
        epochs: int = 100,
        verbose: bool = True
    ) -> Dict:
        if verbose:
            print(f"\nStarting temporal GCN training on {self.device}...")
            print(f"Model: {self.model}")
            print(f"Number of time steps: {len(data_list)}")
        
        best_val_acc = 0.0
        best_model_state = None
        
        for epoch in range(epochs):
            start_time = time.time()
            
            train_loss, train_acc, train_f1 = self.train_epoch(data_list, train_mask)
            val_loss, val_acc, val_f1 = self.validate(data_list, val_mask)
            
            epoch_time = time.time() - start_time
            
            message_stats = None
            if hasattr(self.model, 'get_message_stats'):
                message_stats = self.model.get_message_stats()
            
            self.metrics_tracker.update_epoch(
                train_loss=train_loss,
                train_acc=train_acc,
                train_f1=train_f1,
                val_loss=val_loss,
                val_acc=val_acc,
                val_f1=val_f1,
                epoch_time=epoch_time,
                message_stats=message_stats
            )
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                      f"Time: {epoch_time:.2f}s")
            
            if self.early_stopping(val_acc):
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                break
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        test_acc, test_f1, test_precision, test_recall = self.test(data_list, test_mask)
        self.metrics_tracker.update_test(test_acc, test_f1, test_precision, test_recall)
        
        if verbose:
            print(f"\nTest Results:")
            print(f"  Accuracy:  {test_acc:.4f}")
            print(f"  F1 Score:  {test_f1:.4f}")
            print(f"  Precision: {test_precision:.4f}")
            print(f"  Recall:    {test_recall:.4f}")
        
        return self.metrics_tracker.get_summary()

    def get_metrics_history(self) -> Dict:
        return self.metrics_tracker.get_full_history()


class TemporalNormalizationComparator:
    def __init__(
        self,
        normalizations: List[str] = ['symmetric', 'row', 'column', 'mean', 'sum'],
        aggregator_types: List[str] = ['gru']
    ):
        self.normalizations = normalizations
        self.aggregator_types = aggregator_types
        self.results = {}

    def run_comparison(
        self,
        data_list: List[Any],
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        test_mask: torch.Tensor,
        in_channels: int,
        hidden_channels: List[int],
        out_channels: int,
        temporal_hidden_dim: int = 64,
        num_rnn_layers: int = 1,
        epochs: int = 100,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        dropout: float = 0.5,
        early_stopping_mode: str = 'max',
        collect_message_stats: bool = True,
        device: Optional[torch.device] = None,
        verbose: bool = True
    ) -> Dict:
        from src.models.gcn_model import TemporalGCNBehaviorPredictor
        
        for norm in self.normalizations:
            for agg_type in self.aggregator_types:
                key = f"{norm}_{agg_type}"
                
                if verbose:
                    print(f"\n{'='*60}")
                    print(f"Training with normalization: {norm}, aggregator: {agg_type}")
                    print(f"{'='*60}")
                
                model = TemporalGCNBehaviorPredictor(
                    in_channels=in_channels,
                    hidden_channels=hidden_channels,
                    out_channels=out_channels,
                    temporal_hidden_dim=temporal_hidden_dim,
                    aggregator_type=agg_type,
                    num_rnn_layers=num_rnn_layers,
                    dropout=dropout,
                    normalization=norm
                )
                
                trainer = TemporalGCNTrainer(
                    model=model,
                    device=device,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    early_stopping_mode=early_stopping_mode,
                    collect_message_stats=collect_message_stats
                )
                
                summary = trainer.train(
                    data_list=data_list,
                    train_mask=train_mask,
                    val_mask=val_mask,
                    test_mask=test_mask,
                    epochs=epochs,
                    verbose=verbose
                )
                
                history = trainer.get_metrics_history()
                
                self.results[key] = {
                    'summary': summary,
                    'history': history,
                    'model': model,
                    'normalization': norm,
                    'aggregator': agg_type
                }
        
        return self.results

    def get_comparison_summary(self) -> Dict:
        summary = {}
        
        for key, result in self.results.items():
            summary[key] = {
                'test_acc': result['summary']['test_acc'],
                'test_f1': result['summary']['test_f1'],
                'test_precision': result['summary']['test_precision'],
                'test_recall': result['summary']['test_recall'],
                'best_val_acc': result['summary']['best_val_acc'],
                'avg_epoch_time': result['summary']['avg_epoch_time'],
                'total_epochs': result['summary']['total_epochs'],
                'normalization': result['normalization'],
                'aggregator': result['aggregator']
            }
        
        return summary


def compute_hit_rate_at_k(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int = 10
) -> float:
    batch_size = labels.size(0)
    if batch_size == 0:
        return 0.0
    
    _, top_k_indices = logits.topk(k, dim=1)
    labels_expanded = labels.unsqueeze(1).expand(-1, k)
    hits = (top_k_indices == labels_expanded).any(dim=1)
    hit_rate = hits.float().mean().item()
    
    return hit_rate


def compute_hit_rate_per_user(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int = 10
) -> torch.Tensor:
    batch_size = labels.size(0)
    if batch_size == 0:
        return torch.tensor([])
    
    _, top_k_indices = logits.topk(k, dim=1)
    labels_expanded = labels.unsqueeze(1).expand(-1, k)
    hits = (top_k_indices == labels_expanded).any(dim=1)
    
    return hits.float()


class HypergraphMetricsTracker(MetricsTracker):
    def __init__(self):
        super().__init__()
        self.metrics_history['hit_rate@10'] = []
        self.metrics_history['sparse_hit_rate@10'] = []
        self.metrics_history['dense_hit_rate@10'] = []

    def update_hit_rate(
        self,
        hit_rate: float,
        sparse_hit_rate: Optional[float] = None,
        dense_hit_rate: Optional[float] = None
    ):
        self.metrics_history['hit_rate@10'].append(hit_rate)
        if sparse_hit_rate is not None:
            self.metrics_history['sparse_hit_rate@10'].append(sparse_hit_rate)
        if dense_hit_rate is not None:
            self.metrics_history['dense_hit_rate@10'].append(dense_hit_rate)

    def get_summary(self) -> Dict:
        base_summary = super().get_summary()
        
        hit_rate_list = self.metrics_history.get('hit_rate@10', [])
        sparse_hit_rate_list = self.metrics_history.get('sparse_hit_rate@10', [])
        dense_hit_rate_list = self.metrics_history.get('dense_hit_rate@10', [])
        
        base_summary.update({
            'hit_rate@10': hit_rate_list[-1] if hit_rate_list else 0.0,
            'sparse_hit_rate@10': sparse_hit_rate_list[-1] if sparse_hit_rate_list else 0.0,
            'dense_hit_rate@10': dense_hit_rate_list[-1] if dense_hit_rate_list else 0.0,
            'avg_hit_rate@10': np.mean(hit_rate_list) if hit_rate_list else 0.0
        })
        
        return base_summary


def compute_user_activity_weights(
    click_history: torch.Tensor,
    click_sequences: Optional[list] = None,
    num_time_steps: int = 1,
    sparse_user_mask: Optional[torch.Tensor] = None,
    weight_factor: float = 2.0,
    smoothing: float = 1.0
) -> torch.Tensor:
    num_users = click_history.size(0)
    
    if click_sequences is not None and len(click_sequences) > 0:
        total_clicks = torch.zeros(num_users, device=click_history.device)
        for t in range(len(click_sequences)):
            clicks_t = click_sequences[t].to(click_history.device)
            total_clicks += clicks_t.sum(dim=1)
    else:
        total_clicks = click_history.sum(dim=1)
    
    activity = total_clicks + smoothing
    min_activity = activity.min().item()
    max_activity = activity.max().item()
    
    if max_activity > min_activity:
        normalized_activity = (activity - min_activity) / (max_activity - min_activity)
        weights = 1.0 + (weight_factor - 1.0) * (1.0 - normalized_activity)
    else:
        weights = torch.ones(num_users, device=click_history.device)
    
    if sparse_user_mask is not None:
        sparse_user_mask = sparse_user_mask.to(click_history.device)
        weights = torch.where(
            sparse_user_mask,
            weights * weight_factor,
            weights
        )
    
    return weights


class HypergraphTrainer:
    def __init__(
        self,
        model: nn.Module,
        num_users: int,
        num_items: int,
        device: Optional[torch.device] = None,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        patience: int = 15,
        use_dual_early_stopping: bool = True,
        min_delta_acc: float = 0.0,
        min_delta_loss: float = 0.0,
        acc_mode: str = 'max',
        loss_mode: str = 'min',
        both_needed_for_early_stop: bool = True,
        collect_attention: bool = True,
        k_for_hit_rate: int = 10,
        use_dynamic_loss_weights: bool = True,
        loss_weight_factor: float = 2.0,
        weight_smoothing: float = 1.0
    ):
        self.model = model
        self.num_users = num_users
        self.num_items = num_items
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        
        self.use_dual_early_stopping = use_dual_early_stopping
        
        if use_dual_early_stopping:
            self.early_stopping = DualMetricEarlyStopping(
                patience=patience,
                min_delta_acc=min_delta_acc,
                min_delta_loss=min_delta_loss,
                acc_mode=acc_mode,
                loss_mode=loss_mode,
                both_needed=both_needed_for_early_stop
            )
        else:
            self.early_stopping = EarlyStopping(
                patience=patience,
                mode=acc_mode
            )
        
        self.metrics_tracker = HypergraphMetricsTracker()
        self.collect_attention = collect_attention
        self.k_for_hit_rate = k_for_hit_rate
        
        self.use_dynamic_loss_weights = use_dynamic_loss_weights
        self.loss_weight_factor = loss_weight_factor
        self.weight_smoothing = weight_smoothing
        
        self.attention_history = []
        self.loss_weights_history = []

    def train_epoch(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        hyperedges: list,
        hyperedge_sizes: torch.Tensor,
        user_node_offset: int,
        item_node_offset: int,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
        sparse_user_mask: Optional[torch.Tensor] = None,
        click_sequences: Optional[list] = None
    ) -> Tuple[float, float, float, float]:
        self.model.train()
        self.optimizer.zero_grad()
        
        user_features = user_features.to(self.device)
        click_history = click_history.to(self.device)
        hyperedge_sizes = hyperedge_sizes.to(self.device)
        labels = labels.to(self.device)
        train_mask = train_mask.to(self.device)
        
        logits, attention_info = self.model(
            user_features,
            click_history,
            hyperedges,
            hyperedge_sizes,
            user_node_offset,
            item_node_offset,
            return_attention=self.collect_attention
        )
        
        if attention_info is not None:
            self.attention_history.append(attention_info)
        
        if self.use_dynamic_loss_weights:
            loss_weights = compute_user_activity_weights(
                click_history=click_history,
                click_sequences=click_sequences,
                sparse_user_mask=sparse_user_mask,
                weight_factor=self.loss_weight_factor,
                smoothing=self.weight_smoothing
            )
            self.loss_weights_history.append(loss_weights.cpu().clone())
            
            loss_per_sample = self.criterion(logits[train_mask], labels[train_mask])
            weights_train = loss_weights[train_mask]
            loss = (loss_per_sample * weights_train).mean()
        else:
            loss_per_sample = self.criterion(logits[train_mask], labels[train_mask])
            loss = loss_per_sample.mean()
        
        loss.backward()
        self.optimizer.step()
        
        train_preds = logits[train_mask].argmax(dim=1)
        train_labels = labels[train_mask].cpu().numpy()
        train_preds_np = train_preds.cpu().numpy()
        
        train_acc = accuracy_score(train_labels, train_preds_np)
        train_f1 = f1_score(train_labels, train_preds_np, average='weighted')
        
        hit_rate = compute_hit_rate_at_k(
            logits[train_mask], labels[train_mask], k=self.k_for_hit_rate
        )
        
        sparse_hit_rate = None
        if sparse_user_mask is not None:
            sparse_user_mask = sparse_user_mask.to(self.device)
            sparse_train_mask = train_mask & sparse_user_mask
            if sparse_train_mask.sum() > 0:
                sparse_hit_rate = compute_hit_rate_at_k(
                    logits[sparse_train_mask], labels[sparse_train_mask], k=self.k_for_hit_rate
                )
        
        return loss.item(), train_acc, train_f1, hit_rate

    def validate(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        hyperedges: list,
        hyperedge_sizes: torch.Tensor,
        user_node_offset: int,
        item_node_offset: int,
        labels: torch.Tensor,
        val_mask: torch.Tensor,
        sparse_user_mask: Optional[torch.Tensor] = None
    ) -> Tuple[float, float, float, float, Optional[float]]:
        self.model.eval()
        
        with torch.no_grad():
            user_features = user_features.to(self.device)
            click_history = click_history.to(self.device)
            hyperedge_sizes = hyperedge_sizes.to(self.device)
            labels = labels.to(self.device)
            val_mask = val_mask.to(self.device)
            
            logits, _ = self.model(
                user_features,
                click_history,
                hyperedges,
                hyperedge_sizes,
                user_node_offset,
                item_node_offset,
                return_attention=False
            )
            
            val_loss = self.criterion(logits[val_mask], labels[val_mask]).item()
            
            val_preds = logits[val_mask].argmax(dim=1)
            val_labels = labels[val_mask].cpu().numpy()
            val_preds_np = val_preds.cpu().numpy()
            
            val_acc = accuracy_score(val_labels, val_preds_np)
            val_f1 = f1_score(val_labels, val_preds_np, average='weighted')
            
            hit_rate = compute_hit_rate_at_k(
                logits[val_mask], labels[val_mask], k=self.k_for_hit_rate
            )
            
            sparse_hit_rate = None
            if sparse_user_mask is not None:
                sparse_user_mask = sparse_user_mask.to(self.device)
                sparse_val_mask = val_mask & sparse_user_mask
                if sparse_val_mask.sum() > 0:
                    sparse_hit_rate = compute_hit_rate_at_k(
                        logits[sparse_val_mask], labels[sparse_val_mask], k=self.k_for_hit_rate
                    )
        
        return val_loss, val_acc, val_f1, hit_rate, sparse_hit_rate

    def test(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        hyperedges: list,
        hyperedge_sizes: torch.Tensor,
        user_node_offset: int,
        item_node_offset: int,
        labels: torch.Tensor,
        test_mask: torch.Tensor,
        sparse_user_mask: Optional[torch.Tensor] = None,
        dense_user_mask: Optional[torch.Tensor] = None,
        return_attention: bool = True
    ) -> Tuple[float, float, float, float, float, Optional[float], Optional[float], Optional[Dict]]:
        self.model.eval()
        
        with torch.no_grad():
            user_features = user_features.to(self.device)
            click_history = click_history.to(self.device)
            hyperedge_sizes = hyperedge_sizes.to(self.device)
            labels = labels.to(self.device)
            test_mask = test_mask.to(self.device)
            
            logits, attention_info = self.model(
                user_features,
                click_history,
                hyperedges,
                hyperedge_sizes,
                user_node_offset,
                item_node_offset,
                return_attention=return_attention
            )
            
            test_preds = logits[test_mask].argmax(dim=1)
            test_labels = labels[test_mask].cpu().numpy()
            test_preds_np = test_preds.cpu().numpy()
            
            test_acc = accuracy_score(test_labels, test_preds_np)
            test_f1 = f1_score(test_labels, test_preds_np, average='weighted')
            test_precision = precision_score(test_labels, test_preds_np, average='weighted', zero_division=0)
            test_recall = recall_score(test_labels, test_preds_np, average='weighted', zero_division=0)
            
            hit_rate = compute_hit_rate_at_k(
                logits[test_mask], labels[test_mask], k=self.k_for_hit_rate
            )
            
            sparse_hit_rate = None
            dense_hit_rate = None
            
            if sparse_user_mask is not None:
                sparse_user_mask = sparse_user_mask.to(self.device)
                sparse_test_mask = test_mask & sparse_user_mask
                if sparse_test_mask.sum() > 0:
                    sparse_hit_rate = compute_hit_rate_at_k(
                        logits[sparse_test_mask], labels[sparse_test_mask], k=self.k_for_hit_rate
                    )
            
            if dense_user_mask is not None:
                dense_user_mask = dense_user_mask.to(self.device)
                dense_test_mask = test_mask & dense_user_mask
                if dense_test_mask.sum() > 0:
                    dense_hit_rate = compute_hit_rate_at_k(
                        logits[dense_test_mask], labels[dense_test_mask], k=self.k_for_hit_rate
                    )
        
        return test_acc, test_f1, test_precision, test_recall, hit_rate, sparse_hit_rate, dense_hit_rate, attention_info

    def train(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        hyperedges: list,
        hyperedge_sizes: torch.Tensor,
        user_node_offset: int,
        item_node_offset: int,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        test_mask: torch.Tensor,
        sparse_user_mask: Optional[torch.Tensor] = None,
        dense_user_mask: Optional[torch.Tensor] = None,
        click_sequences: Optional[list] = None,
        epochs: int = 100,
        verbose: bool = True
    ) -> Dict:
        if verbose:
            print(f"\nStarting Hypergraph Network training on {self.device}...")
            print(f"Model: {self.model}")
            print(f"K for HitRate: {self.k_for_hit_rate}")
            print(f"Use Dual Early Stopping: {self.use_dual_early_stopping}")
            print(f"Use Dynamic Loss Weights: {self.use_dynamic_loss_weights}")
        
        best_val_hit_rate = 0.0
        best_model_state = None
        
        for epoch in range(epochs):
            start_time = time.time()
            
            train_loss, train_acc, train_f1, train_hit_rate = self.train_epoch(
                user_features, click_history, hyperedges, hyperedge_sizes,
                user_node_offset, item_node_offset, labels, train_mask,
                sparse_user_mask, click_sequences
            )
            
            val_loss, val_acc, val_f1, val_hit_rate, sparse_val_hit_rate = self.validate(
                user_features, click_history, hyperedges, hyperedge_sizes,
                user_node_offset, item_node_offset, labels, val_mask,
                sparse_user_mask
            )
            
            epoch_time = time.time() - start_time
            
            self.metrics_tracker.update_epoch(
                train_loss=train_loss,
                train_acc=train_acc,
                train_f1=train_f1,
                val_loss=val_loss,
                val_acc=val_acc,
                val_f1=val_f1,
                epoch_time=epoch_time
            )
            
            self.metrics_tracker.update_hit_rate(val_hit_rate, sparse_val_hit_rate)
            
            if val_hit_rate > best_val_hit_rate:
                best_val_hit_rate = val_hit_rate
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            if verbose and (epoch + 1) % 10 == 0:
                sparse_str = f", Sparse HR@10: {sparse_val_hit_rate:.4f}" if sparse_val_hit_rate is not None else ""
                print(f"Epoch [{epoch+1}/{epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                      f"Val HitRate@{self.k_for_hit_rate}: {val_hit_rate:.4f}{sparse_str}, "
                      f"Time: {epoch_time:.2f}s")
            
            if self.use_dual_early_stopping:
                if self.early_stopping(val_acc, val_loss):
                    if verbose:
                        print(f"\nEarly stopping at epoch {epoch+1} (both val_acc and val_loss not improving)")
                    break
            else:
                if self.early_stopping(val_acc):
                    if verbose:
                        print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        results = self.test(
            user_features, click_history, hyperedges, hyperedge_sizes,
            user_node_offset, item_node_offset, labels, test_mask,
            sparse_user_mask, dense_user_mask,
            return_attention=self.collect_attention
        )
        
        test_acc, test_f1, test_precision, test_recall, test_hit_rate, sparse_hit_rate, dense_hit_rate, attention_info = results
        
        self.metrics_tracker.update_test(test_acc, test_f1, test_precision, test_recall)
        
        summary = self.metrics_tracker.get_summary()
        summary['test_hit_rate@10'] = test_hit_rate
        summary['sparse_test_hit_rate@10'] = sparse_hit_rate if sparse_hit_rate is not None else 0.0
        summary['dense_test_hit_rate@10'] = dense_hit_rate if dense_hit_rate is not None else 0.0
        
        if verbose:
            print(f"\nTest Results:")
            print(f"  Accuracy:    {test_acc:.4f}")
            print(f"  F1 Score:    {test_f1:.4f}")
            print(f"  HitRate@{self.k_for_hit_rate}: {test_hit_rate:.4f}")
            if sparse_hit_rate is not None:
                print(f"  Sparse HitRate@{self.k_for_hit_rate}: {sparse_hit_rate:.4f}")
            if dense_hit_rate is not None:
                print(f"  Dense HitRate@{self.k_for_hit_rate}: {dense_hit_rate:.4f}")
        
        return summary

    def get_attention_history(self) -> list:
        return self.attention_history

    def get_metrics_history(self) -> Dict:
        return self.metrics_tracker.get_full_history()


class HypergraphVsGCNComparator:
    def __init__(
        self,
        num_users: int,
        num_items: int,
        k_for_hit_rate: int = 10
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.k_for_hit_rate = k_for_hit_rate
        self.results = {}

    def run_comparison(
        self,
        hypergraph_config: Dict,
        gcn_config: Optional[Dict] = None,
        epochs: int = 100,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        device: Optional[torch.device] = None,
        verbose: bool = True
    ) -> Dict:
        from src.models.hypergraph_model import TemporalHypergraphNet
        from src.models.gcn_model import GCNBehaviorPredictor
        
        user_features = hypergraph_config['user_features']
        click_history = hypergraph_config['click_history']
        hyperedges = hypergraph_config['hyperedges']
        hyperedge_sizes = hypergraph_config['hyperedge_sizes']
        labels = hypergraph_config['labels']
        train_mask = hypergraph_config['train_mask']
        val_mask = hypergraph_config['val_mask']
        test_mask = hypergraph_config['test_mask']
        user_node_offset = hypergraph_config.get('user_node_offset', 0)
        item_node_offset = hypergraph_config.get('item_node_offset', self.num_users)
        sparse_user_mask = hypergraph_config.get('sparse_user_mask')
        dense_user_mask = hypergraph_config.get('dense_user_mask')
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Training Temporal Hypergraph Network")
            print(f"{'='*60}")
        
        hypergraph_model = TemporalHypergraphNet(
            num_users=self.num_users,
            num_items=self.num_items,
            user_feature_dim=hypergraph_config['user_feature_dim'],
            item_feature_dim=hypergraph_config['item_feature_dim'],
            hidden_dims=hypergraph_config.get('hidden_dims', [256, 128, 64]),
            num_attention_heads=hypergraph_config.get('num_attention_heads', 4),
            hypergraph_attention_dim=hypergraph_config.get('hypergraph_attention_dim', 64),
            dropout=hypergraph_config.get('dropout', 0.5),
            use_co_attention=hypergraph_config.get('use_co_attention', True)
        )
        
        use_dual_early_stopping = hypergraph_config.get('use_dual_early_stopping', True)
        use_dynamic_loss_weights = hypergraph_config.get('use_dynamic_loss_weights', True)
        
        hypergraph_trainer = HypergraphTrainer(
            model=hypergraph_model,
            num_users=self.num_users,
            num_items=self.num_items,
            device=device,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            use_dual_early_stopping=use_dual_early_stopping,
            min_delta_acc=hypergraph_config.get('min_delta_acc', 0.0),
            min_delta_loss=hypergraph_config.get('min_delta_loss', 0.0),
            acc_mode=hypergraph_config.get('acc_mode', 'max'),
            use_dynamic_loss_weights=use_dynamic_loss_weights,
            loss_weight_factor=hypergraph_config.get('loss_weight_factor', 2.0),
            weight_smoothing=hypergraph_config.get('weight_smoothing', 1.0),
            k_for_hit_rate=self.k_for_hit_rate
        )
        
        click_sequences = hypergraph_config.get('click_sequences')
        
        hypergraph_summary = hypergraph_trainer.train(
            user_features=user_features,
            click_history=click_history,
            hyperedges=hyperedges,
            hyperedge_sizes=hyperedge_sizes,
            user_node_offset=user_node_offset,
            item_node_offset=item_node_offset,
            labels=labels,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            sparse_user_mask=sparse_user_mask,
            dense_user_mask=dense_user_mask,
            click_sequences=click_sequences,
            epochs=epochs,
            verbose=verbose
        )
        
        self.results['hypergraph'] = {
            'summary': hypergraph_summary,
            'history': hypergraph_trainer.get_metrics_history(),
            'model': hypergraph_model,
            'attention_history': hypergraph_trainer.get_attention_history()
        }
        
        if gcn_config is not None and gcn_config.get('run_gcn_comparison', False):
            if verbose:
                print(f"\n{'='*60}")
                print(f"Training GCN Baseline for Comparison")
                print(f"{'='*60}")
            
            from src.utils.trainer import GCNTrainer
            from torch_geometric.data import Data
            
            gcn_data = Data(
                x=hypergraph_config['gcn_x'],
                edge_index=hypergraph_config['gcn_edge_index'],
                y=labels
            )
            
            gcn_model = GCNBehaviorPredictor(
                in_channels=hypergraph_config['gcn_in_channels'],
                hidden_channels=gcn_config.get('gcn_hidden_dims', [128, 64]),
                out_channels=self.num_items,
                dropout=gcn_config.get('dropout', 0.5),
                normalization=gcn_config.get('gcn_normalization', 'symmetric')
            )
            
            gcn_trainer = GCNTrainer(
                model=gcn_model,
                device=device,
                learning_rate=learning_rate,
                weight_decay=weight_decay
            )
            
            gcn_summary = gcn_trainer.train(
                data=gcn_data,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                epochs=epochs,
                verbose=verbose
            )
            
            self.results['gcn'] = {
                'summary': gcn_summary,
                'history': gcn_trainer.get_metrics_history(),
                'model': gcn_model
            }
        
        return self.results

    def get_comparison_summary(self) -> Dict:
        summary = {}
        
        for model_type, result in self.results.items():
            s = result['summary']
            summary[model_type] = {
                'test_acc': s.get('test_acc', 0.0),
                'test_f1': s.get('test_f1', 0.0),
                'hit_rate@10': s.get('test_hit_rate@10', 0.0),
                'sparse_hit_rate@10': s.get('sparse_test_hit_rate@10', 0.0),
                'dense_hit_rate@10': s.get('dense_test_hit_rate@10', 0.0),
                'best_val_hit_rate@10': s.get('best_val_acc', 0.0) if model_type == 'gcn' else s.get('avg_hit_rate@10', 0.0),
                'avg_epoch_time': s.get('avg_epoch_time', 0.0),
                'total_epochs': s.get('total_epochs', 0)
            }
        
        return summary
