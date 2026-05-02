import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, List, Dict, Any, Callable
import numpy as np
import copy
from collections import defaultdict
import scipy.stats as stats
from scipy import linalg


class SocialNeighborAugmenter:
    def __init__(
        self,
        social_edge_index: torch.Tensor,
        num_users: int,
        neighbor_weight: float = 0.5
    ):
        self.social_edge_index = social_edge_index
        self.num_users = num_users
        self.neighbor_weight = neighbor_weight
        
        self.neighbor_dict = self._build_neighbor_dict()

    def _build_neighbor_dict(self) -> Dict[int, List[int]]:
        neighbor_dict = defaultdict(list)
        
        if self.social_edge_index is not None and self.social_edge_index.numel() > 0:
            row, col = self.social_edge_index.cpu().numpy()
            
            for u, v in zip(row, col):
                neighbor_dict[u].append(v)
        
        return neighbor_dict

    def get_neighbors(self, user_id: int, max_neighbors: int = 10) -> List[int]:
        neighbors = self.neighbor_dict.get(user_id, [])
        if len(neighbors) > max_neighbors:
            return np.random.choice(neighbors, max_neighbors, replace=False).tolist()
        return neighbors

    def augment_support_set_with_neighbors(
        self,
        user_id: int,
        click_sequences: list,
        next_clicks: list,
        base_support_data: List[Tuple],
        max_neighbor_contributions: int = 5
    ) -> List[Tuple]:
        augmented_support = list(base_support_data)
        
        neighbors = self.get_neighbors(user_id, max_neighbors=max_neighbor_contributions)
        
        for neighbor_id in neighbors:
            neighbor_interactions = []
            
            for t in range(len(click_sequences)):
                neighbor_clicks = click_sequences[t][neighbor_id]
                if (neighbor_clicks > 0).any():
                    if t < len(next_clicks):
                        neighbor_next = next_clicks[t][neighbor_id]
                    else:
                        neighbor_next = -1
                    neighbor_interactions.append((neighbor_clicks, neighbor_next, t, neighbor_id))
            
            if len(neighbor_interactions) > 0:
                np.random.shuffle(neighbor_interactions)
                num_to_add = min(2, len(neighbor_interactions))
                for item in neighbor_interactions[:num_to_add]:
                    augmented_support.append(item)
        
        return augmented_support

    def get_neighbor_click_aggregate(
        self,
        user_id: int,
        click_sequences: list,
        time_step: int
    ) -> Optional[torch.Tensor]:
        neighbors = self.get_neighbors(user_id)
        
        if len(neighbors) == 0 or time_step >= len(click_sequences):
            return None
        
        neighbor_clicks_list = []
        for neighbor_id in neighbors:
            neighbor_clicks = click_sequences[time_step][neighbor_id]
            neighbor_clicks_list.append(neighbor_clicks)
        
        if len(neighbor_clicks_list) > 0:
            stacked_clicks = torch.stack(neighbor_clicks_list)
            aggregated_clicks = stacked_clicks.mean(dim=0)
            return aggregated_clicks
        
        return None


class MetaTaskDataset(Dataset):
    def __init__(
        self,
        user_features: torch.Tensor,
        click_sequences: list,
        next_clicks: list,
        user_indices: List[int],
        num_support: int = 5,
        num_query: int = 10,
        min_clicks_per_user: int = 1,
        social_edge_index: Optional[torch.Tensor] = None,
        use_social_neighbor_augmentation: bool = True,
        max_neighbor_contributions: int = 5
    ):
        self.user_features = user_features
        self.click_sequences = click_sequences
        self.next_clicks = next_clicks
        self.user_indices = user_indices
        self.num_support = num_support
        self.num_query = num_query
        self.min_clicks_per_user = min_clicks_per_user
        self.social_edge_index = social_edge_index
        self.use_social_neighbor_augmentation = use_social_neighbor_augmentation
        self.max_neighbor_contributions = max_neighbor_contributions
        
        self.social_augmenter = None
        if use_social_neighbor_augmentation and social_edge_index is not None:
            num_users = user_features.size(0) if user_features is not None else 0
            self.social_augmenter = SocialNeighborAugmenter(
                social_edge_index=social_edge_index,
                num_users=num_users,
                neighbor_weight=0.5
            )
        
        self._validate_users()

    def _validate_users(self):
        valid_users = []
        for user_id in self.user_indices:
            total_clicks = 0
            for t in range(len(self.click_sequences)):
                clicks = self.click_sequences[t][user_id]
                total_clicks += (clicks > 0).sum().item()
            
            if total_clicks >= self.min_clicks_per_user:
                valid_users.append(user_id)
        
        self.user_indices = valid_users
        print(f"Valid users for meta-learning: {len(self.user_indices)}")

    def __len__(self):
        return len(self.user_indices)

    def __getitem__(self, idx):
        user_id = self.user_indices[idx]
        
        user_feat = self.user_features[user_id]
        
        time_steps = list(range(len(self.click_sequences)))
        np.random.shuffle(time_steps)
        
        support_time_steps = time_steps[:self.num_support]
        query_time_steps = time_steps[self.num_support:self.num_support + self.num_query]
        
        base_support_data = []
        for t in support_time_steps:
            click_hist = self.click_sequences[t][user_id]
            if t < len(self.next_clicks):
                next_click = self.next_clicks[t][user_id]
            else:
                next_click = -1
            base_support_data.append((click_hist, next_click, t, user_id))
        
        if self.use_social_neighbor_augmentation and self.social_augmenter is not None:
            support_data = self.social_augmenter.augment_support_set_with_neighbors(
                user_id=user_id,
                click_sequences=self.click_sequences,
                next_clicks=self.next_clicks,
                base_support_data=base_support_data,
                max_neighbor_contributions=self.max_neighbor_contributions
            )
        else:
            support_data = base_support_data
        
        query_data = []
        for t in query_time_steps:
            click_hist = self.click_sequences[t][user_id]
            if t < len(self.next_clicks):
                next_click = self.next_clicks[t][user_id]
            else:
                next_click = -1
            query_data.append((click_hist, next_click, t, user_id))
        
        neighbor_info = None
        if self.social_augmenter is not None:
            neighbors = self.social_augmenter.get_neighbors(user_id)
            neighbor_info = {
                'neighbor_ids': neighbors,
                'num_neighbors': len(neighbors)
            }
        
        return {
            'user_id': user_id,
            'user_features': user_feat,
            'support_data': support_data,
            'query_data': query_data,
            'base_support_size': len(base_support_data),
            'augmented_support_size': len(support_data),
            'neighbor_info': neighbor_info
        }


class MAML(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        meta_lr: float = 0.001,
        first_order: bool = False,
        device: Optional[torch.device] = None
    ):
        super(MAML, self).__init__()
        
        self.model = model
        self.inner_lr = inner_lr
        self.meta_lr = meta_lr
        self.first_order = first_order
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model.to(self.device)
        
        self.meta_optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=meta_lr
        )
        
        self._loss_fn = nn.CrossEntropyLoss()

    def clone_model(self) -> nn.Module:
        cloned = copy.deepcopy(self.model)
        cloned.to(self.device)
        return cloned

    def inner_loop_update(
        self,
        model: nn.Module,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        user_features: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        num_inner_steps: int = 1
    ) -> nn.Module:
        cloned = self.clone_model()
        cloned.load_state_dict(model.state_dict())
        
        inner_optimizer = torch.optim.SGD(
            cloned.parameters(),
            lr=self.inner_lr
        )
        
        for _ in range(num_inner_steps):
            inner_optimizer.zero_grad()
            
            logits, _ = cloned(
                user_features=user_features,
                click_history=support_x,
                social_edge_index=social_edge_index,
                rebuild_graph=True
            )
            
            loss = self._loss_fn(logits, support_y)
            loss.backward()
            
            if self.first_order:
                for param in cloned.parameters():
                    if param.grad is not None:
                        param.data -= self.inner_lr * param.grad.data
            else:
                inner_optimizer.step()
        
        return cloned

    def forward(
        self,
        batch_tasks: List[Dict],
        user_features: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        num_inner_steps: int = 1
    ) -> Tuple[torch.Tensor, Dict]:
        meta_loss = 0.0
        support_losses = []
        query_losses = []
        query_accs = []
        
        for task in batch_tasks:
            user_id = task['user_id']
            user_feat = user_features[user_id].unsqueeze(0)
            
            support_data = task['support_data']
            query_data = task['query_data']
            
            if len(support_data) == 0 or len(query_data) == 0:
                continue
            
            support_x = torch.stack([d[0] for d in support_data]).to(self.device)
            support_y = torch.tensor([d[1] for d in support_data], dtype=torch.long).to(self.device)
            
            query_x = torch.stack([d[0] for d in query_data]).to(self.device)
            query_y = torch.tensor([d[1] for d in query_data], dtype=torch.long).to(self.device)
            
            avg_support_x = support_x.mean(dim=0).unsqueeze(0)
            avg_query_x = query_x.mean(dim=0).unsqueeze(0)
            
            with torch.no_grad():
                initial_logits, _ = self.model(
                    user_features=user_features,
                    click_history=avg_support_x[0].unsqueeze(0),
                    social_edge_index=social_edge_index
                )
                initial_support_loss = self._loss_fn(
                    initial_logits[user_id].unsqueeze(0), 
                    support_y[0].unsqueeze(0) if len(support_y) > 0 else support_y
                )
                support_losses.append(initial_support_loss.item())
            
            adapted_model = self.inner_loop_update(
                self.model,
                avg_support_x[0].unsqueeze(0),
                support_y[0].unsqueeze(0) if len(support_y) > 0 else support_y,
                user_features,
                social_edge_index,
                num_inner_steps
            )
            
            for i in range(min(1, len(query_x))):
                logits, _ = adapted_model(
                    user_features=user_features,
                    click_history=query_x[i].unsqueeze(0),
                    social_edge_index=social_edge_index
                )
                
                q_loss = self._loss_fn(
                    logits[user_id].unsqueeze(0), 
                    query_y[i].unsqueeze(0)
                )
                meta_loss = meta_loss + q_loss
                
                query_losses.append(q_loss.item())
                
                preds = logits[user_id].argmax(dim=-1)
                acc = (preds == query_y[i]).float().mean().item()
                query_accs.append(acc)
        
        num_tasks = len(batch_tasks)
        if num_tasks > 0:
            meta_loss = meta_loss / num_tasks
        
        stats = {
            'support_loss': np.mean(support_losses) if support_losses else 0.0,
            'query_loss': np.mean(query_losses) if query_losses else 0.0,
            'query_acc': np.mean(query_accs) if query_accs else 0.0,
            'num_tasks': num_tasks
        }
        
        return meta_loss, stats

    def meta_update(self, meta_loss: torch.Tensor):
        self.meta_optimizer.zero_grad()
        meta_loss.backward()
        self.meta_optimizer.step()

    def fine_tune_on_new_user(
        self,
        user_id: int,
        user_features: torch.Tensor,
        support_clicks: torch.Tensor,
        support_labels: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        num_finetune_steps: int = 5,
        finetune_lr: Optional[float] = None
    ) -> nn.Module:
        if finetune_lr is None:
            finetune_lr = self.inner_lr
        
        cloned = self.clone_model()
        cloned.load_state_dict(self.model.state_dict())
        
        optimizer = torch.optim.SGD(
            cloned.parameters(),
            lr=finetune_lr
        )
        
        for step in range(num_finetune_steps):
            optimizer.zero_grad()
            
            logits, _ = cloned(
                user_features=user_features,
                click_history=support_clicks,
                social_edge_index=social_edge_index
            )
            
            loss = self._loss_fn(logits[user_id].unsqueeze(0), support_labels)
            loss.backward()
            optimizer.step()
        
        return cloned

    def get_model(self) -> nn.Module:
        return self.model


class PrototypicalNetwork(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        embedding_dim: int,
        num_items: int,
        device: Optional[torch.device] = None
    ):
        super(PrototypicalNetwork, self).__init__()
        
        self.encoder = encoder
        self.embedding_dim = embedding_dim
        self.num_items = num_items
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.item_prototypes = nn.Parameter(
            torch.randn(num_items, embedding_dim)
        )
        
        self.to(self.device)

    def compute_user_prototype(
        self,
        user_features: torch.Tensor,
        click_histories: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        user_embeddings = []
        
        for i in range(len(click_histories)):
            clicks = click_histories[i].unsqueeze(0)
            
            logits, causal_info = self.encoder(
                user_features=user_features,
                click_history=clicks,
                social_edge_index=social_edge_index,
                return_causal_info=True
            )
            
            if causal_info is not None and 'user_embeddings' in causal_info:
                user_emb = causal_info['user_embeddings']
            else:
                user_emb = logits
            
            user_embeddings.append(user_emb)
        
        user_embeddings = torch.stack(user_embeddings)
        user_prototype = user_embeddings.mean(dim=0)
        
        return user_prototype

    def forward(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        support_clicks: Optional[torch.Tensor] = None,
        support_labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if support_clicks is not None and support_labels is not None:
            user_prototype = self.compute_user_prototype(
                user_features, support_clicks, social_edge_index
            )
        else:
            logits, causal_info = self.encoder(
                user_features=user_features,
                click_history=click_history,
                social_edge_index=social_edge_index,
                return_causal_info=True
            )
            
            if causal_info is not None and 'user_embeddings' in causal_info:
                user_prototype = causal_info['user_embeddings']
            else:
                user_prototype = logits
        
        similarities = torch.matmul(user_prototype, self.item_prototypes.transpose(-1, -2))
        
        return similarities

    def compute_prototypes_from_support(
        self,
        user_features: torch.Tensor,
        support_clicks: torch.Tensor,
        support_labels: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        unique_items = torch.unique(support_labels)
        
        for item_id in unique_items:
            item_mask = support_labels == item_id
            if item_mask.sum() > 0:
                item_clicks = support_clicks[item_mask]
                
                user_prototype = self.compute_user_prototype(
                    user_features, item_clicks, social_edge_index
                )
                
                self.item_prototypes.data[item_id] = user_prototype.mean(dim=0)
        
        return self.item_prototypes


class ColdStartScenarioGenerator:
    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_time_steps: int,
        random_seed: int = 42
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.num_time_steps = num_time_steps
        self.random_seed = random_seed
        
        np.random.seed(random_seed)

    def generate_cold_start_users(
        self,
        click_sequences: list,
        num_cold_start_users: int = 50,
        min_clicks_for_cold_start: int = 3
    ) -> Tuple[List[int], Dict]:
        user_activity = []
        
        for user_id in range(self.num_users):
            total_clicks = 0
            for t in range(len(click_sequences)):
                clicks = click_sequences[t][user_id]
                total_clicks += (clicks > 0).sum().item()
            user_activity.append((user_id, total_clicks))
        
        user_activity.sort(key=lambda x: x[1])
        
        cold_start_users = []
        warm_users = []
        
        for user_id, total_clicks in user_activity:
            if total_clicks <= min_clicks_for_cold_start and len(cold_start_users) < num_cold_start_users:
                cold_start_users.append(user_id)
            else:
                warm_users.append(user_id)
        
        cold_start_info = {
            'cold_start_users': cold_start_users,
            'warm_users': warm_users,
            'num_cold_start': len(cold_start_users),
            'num_warm': len(warm_users),
            'min_clicks_threshold': min_clicks_for_cold_start
        }
        
        return cold_start_users, cold_start_info

    def generate_long_tail_users(
        self,
        click_sequences: list,
        next_clicks: list,
        long_tail_ratio: float = 0.2
    ) -> Tuple[List[int], Dict]:
        item_popularity = np.zeros(self.num_items)
        
        for t in range(len(click_sequences)):
            for user_id in range(self.num_users):
                clicks = click_sequences[t][user_id]
                clicked_items = torch.where(clicks > 0)[0].cpu().numpy()
                for item_id in clicked_items:
                    item_popularity[item_id] += 1
        
        for t in range(len(next_clicks)):
            for user_id in range(self.num_users):
                item_id = next_clicks[t][user_id]
                if item_id >= 0 and item_id < self.num_items:
                    item_popularity[item_id] += 1
        
        popularity_threshold = np.percentile(item_popularity, long_tail_ratio * 100)
        
        long_tail_users = []
        head_users = []
        
        for user_id in range(self.num_users):
            user_interacted_items = set()
            
            for t in range(len(click_sequences)):
                clicks = click_sequences[t][user_id]
                clicked_items = torch.where(clicks > 0)[0].cpu().numpy()
                for item_id in clicked_items:
                    user_interacted_items.add(item_id)
            
            if t < len(next_clicks):
                user_interacted_items.add(next_clicks[t][user_id])
            
            long_tail_count = 0
            head_count = 0
            
            for item_id in user_interacted_items:
                if item_id >= 0 and item_id < self.num_items:
                    if item_popularity[item_id] <= popularity_threshold:
                        long_tail_count += 1
                    else:
                        head_count += 1
            
            if long_tail_count > head_count:
                long_tail_users.append(user_id)
            else:
                head_users.append(user_id)
        
        long_tail_info = {
            'long_tail_users': long_tail_users,
            'head_users': head_users,
            'num_long_tail': len(long_tail_users),
            'num_head': len(head_users),
            'long_tail_ratio': long_tail_ratio,
            'item_popularity': item_popularity,
            'popularity_threshold': popularity_threshold
        }
        
        return long_tail_users, long_tail_info

    def create_few_shot_task(
        self,
        user_id: int,
        click_sequences: list,
        next_clicks: list,
        num_support_shots: int = 1,
        num_query_shots: int = 5
    ) -> Dict:
        user_interactions = []
        
        for t in range(len(click_sequences)):
            clicks = click_sequences[t][user_id]
            clicked_items = torch.where(clicks > 0)[0].cpu().numpy()
            
            for item_id in clicked_items:
                user_interactions.append((t, 'click', item_id))
            
            if t < len(next_clicks):
                next_click = next_clicks[t][user_id]
                if next_click >= 0:
                    user_interactions.append((t, 'next_click', next_click))
        
        if len(user_interactions) < num_support_shots + num_query_shots:
            return None
        
        np.random.shuffle(user_interactions)
        
        support_interactions = user_interactions[:num_support_shots]
        query_interactions = user_interactions[num_support_shots:num_support_shots + num_query_shots]
        
        return {
            'user_id': user_id,
            'support': support_interactions,
            'query': query_interactions,
            'num_support': num_support_shots,
            'num_query': num_query_shots
        }


class MetaLearningTrainer:
    def __init__(
        self,
        maml_model: MAML,
        num_users: int,
        num_items: int,
        device: Optional[torch.device] = None,
        k_for_hitrate: int = 10
    ):
        self.maml = maml_model
        self.num_users = num_users
        self.num_items = num_items
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.k_for_hitrate = k_for_hitrate
        
        self.training_history = []
        self.finetune_history = []

    def train_epoch(
        self,
        task_dataloader: DataLoader,
        user_features: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        num_inner_steps: int = 1,
        verbose: bool = True
    ) -> Dict:
        self.maml.model.train()
        
        epoch_losses = []
        epoch_support_losses = []
        epoch_query_losses = []
        epoch_query_accs = []
        
        for batch_tasks in task_dataloader:
            meta_loss, stats = self.maml(
                batch_tasks,
                user_features,
                social_edge_index,
                num_inner_steps
            )
            
            if stats['num_tasks'] > 0:
                self.maml.meta_update(meta_loss)
                
                epoch_losses.append(meta_loss.item())
                epoch_support_losses.append(stats['support_loss'])
                epoch_query_losses.append(stats['query_loss'])
                epoch_query_accs.append(stats['query_acc'])
        
        epoch_stats = {
            'meta_loss': np.mean(epoch_losses) if epoch_losses else 0.0,
            'support_loss': np.mean(epoch_support_losses) if epoch_support_losses else 0.0,
            'query_loss': np.mean(epoch_query_losses) if epoch_query_losses else 0.0,
            'query_acc': np.mean(epoch_query_accs) if epoch_query_accs else 0.0
        }
        
        self.training_history.append(epoch_stats)
        
        if verbose:
            print(f"Meta Epoch - "
                  f"Meta Loss: {epoch_stats['meta_loss']:.4f}, "
                  f"Query Acc: {epoch_stats['query_acc']:.4f}")
        
        return epoch_stats

    def evaluate_cold_start(
        self,
        cold_start_users: List[int],
        user_features: torch.Tensor,
        click_sequences: list,
        next_clicks: list,
        social_edge_index: Optional[torch.Tensor] = None,
        num_finetune_shots: int = 1,
        num_finetune_steps: int = 5,
        verbose: bool = True
    ) -> Dict:
        self.maml.model.eval()
        
        hitrates = []
        accuracies = []
        
        for user_id in cold_start_users:
            user_interactions = []
            
            for t in range(len(click_sequences)):
                clicks = click_sequences[t][user_id]
                clicked_items = torch.where(clicks > 0)[0].cpu().numpy()
                
                for item_id in clicked_items:
                    user_interactions.append((t, clicks, item_id))
            
            if len(user_interactions) < num_finetune_shots + 1:
                continue
            
            np.random.shuffle(user_interactions)
            
            support_interactions = user_interactions[:num_finetune_shots]
            query_interactions = user_interactions[num_finetune_shots:]
            
            if len(query_interactions) == 0:
                continue
            
            support_clicks = torch.stack([s[1] for s in support_interactions])
            support_labels = torch.tensor([s[2] for s in support_interactions], dtype=torch.long).to(self.device)
            
            fine_tuned_model = self.maml.fine_tune_on_new_user(
                user_id=user_id,
                user_features=user_features,
                support_clicks=support_clicks,
                support_labels=support_labels,
                social_edge_index=social_edge_index,
                num_finetune_steps=num_finetune_steps
            )
            
            fine_tuned_model.eval()
            
            with torch.no_grad():
                user_hitrates = []
                user_accs = []
                
                for query_t, query_clicks, query_item in query_interactions:
                    query_clicks = query_clicks.unsqueeze(0).to(self.device)
                    
                    logits, _ = fine_tuned_model(
                        user_features=user_features,
                        click_history=query_clicks,
                        social_edge_index=social_edge_index
                    )
                    
                    user_logits = logits[user_id]
                    
                    _, top_k_indices = user_logits.topk(self.k_for_hitrate)
                    hitrate = (query_item == top_k_indices).any().float().item()
                    user_hitrates.append(hitrate)
                    
                    pred = user_logits.argmax()
                    acc = (pred == query_item).float().item()
                    user_accs.append(acc)
                
                if user_hitrates:
                    hitrates.append(np.mean(user_hitrates))
                    accuracies.append(np.mean(user_accs))
        
        results = {
            'hitrate@10': np.mean(hitrates) if hitrates else 0.0,
            'accuracy': np.mean(accuracies) if accuracies else 0.0,
            'num_users_evaluated': len(hitrates),
            'num_finetune_shots': num_finetune_shots
        }
        
        if verbose:
            print(f"\nCold Start Evaluation ({num_finetune_shots}-shot):")
            print(f"  HitRate@{self.k_for_hitrate}: {results['hitrate@10']:.4f}")
            print(f"  Accuracy: {results['accuracy']:.4f}")
            print(f"  Users evaluated: {results['num_users_evaluated']}")
        
        self.finetune_history.append(results)
        
        return results

    def compare_with_baseline(
        self,
        baseline_model: nn.Module,
        cold_start_users: List[int],
        user_features: torch.Tensor,
        click_sequences: list,
        next_clicks: list,
        social_edge_index: Optional[torch.Tensor] = None,
        verbose: bool = True
    ) -> Dict:
        baseline_model.eval()
        self.maml.model.eval()
        
        baseline_hitrates = []
        maml_hitrates = []
        
        for user_id in cold_start_users:
            user_interactions = []
            
            for t in range(len(click_sequences)):
                clicks = click_sequences[t][user_id]
                clicked_items = torch.where(clicks > 0)[0].cpu().numpy()
                
                for item_id in clicked_items:
                    user_interactions.append((t, clicks, item_id))
            
            if len(user_interactions) < 2:
                continue
            
            with torch.no_grad():
                for t, click_hist, true_item in user_interactions:
                    click_hist = click_hist.unsqueeze(0).to(self.device)
                    
                    baseline_logits, _ = baseline_model(
                        user_features=user_features,
                        click_history=click_hist,
                        social_edge_index=social_edge_index
                    )
                    _, baseline_topk = baseline_logits[user_id].topk(self.k_for_hitrate)
                    baseline_hit = (true_item == baseline_topk).any().float().item()
                    baseline_hitrates.append(baseline_hit)
                    
                    maml_logits, _ = self.maml.model(
                        user_features=user_features,
                        click_history=click_hist,
                        social_edge_index=social_edge_index
                    )
                    _, maml_topk = maml_logits[user_id].topk(self.k_for_hitrate)
                    maml_hit = (true_item == maml_topk).any().float().item()
                    maml_hitrates.append(maml_hit)
        
        comparison_results = {
            'baseline_hitrate@10': np.mean(baseline_hitrates) if baseline_hitrates else 0.0,
            'maml_hitrate@10': np.mean(maml_hitrates) if maml_hitrates else 0.0,
            'improvement': (
                (np.mean(maml_hitrates) - np.mean(baseline_hitrates)) 
                if (baseline_hitrates and maml_hitrates) else 0.0
            ),
            'num_samples': len(baseline_hitrates)
        }
        
        if verbose:
            print(f"\nBaseline vs MAML Comparison:")
            print(f"  Baseline HitRate@{self.k_for_hitrate}: {comparison_results['baseline_hitrate@10']:.4f}")
            print(f"  MAML HitRate@{self.k_for_hitrate}:     {comparison_results['maml_hitrate@10']:.4f}")
            print(f"  Improvement:               {comparison_results['improvement']:.4f}")
        
        return comparison_results
