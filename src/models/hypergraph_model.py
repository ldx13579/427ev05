import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from .hypergraph_layers import HypergraphConv, TemporalHypergraphBuilder


class UserItemCoAttention(nn.Module):
    def __init__(
        self,
        user_feature_dim: int,
        item_feature_dim: int,
        hidden_dim: int = 128,
        num_attention_heads: int = 4,
        dropout: float = 0.1
    ):
        super(UserItemCoAttention, self).__init__()
        
        self.user_feature_dim = user_feature_dim
        self.item_feature_dim = item_feature_dim
        self.hidden_dim = hidden_dim
        self.num_attention_heads = num_attention_heads
        self.dropout = dropout
        
        self.user_proj = nn.Linear(user_feature_dim, hidden_dim)
        self.item_proj = nn.Linear(item_feature_dim, hidden_dim)
        
        self.attention_heads = nn.ModuleList()
        for _ in range(num_attention_heads):
            self.attention_heads.append(
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1)
                )
            )
        
        self.history_attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * num_attention_heads + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.user_proj.weight)
        nn.init.xavier_uniform_(self.item_proj.weight)
        nn.init.xavier_uniform_(self.history_attention[0].weight)
        nn.init.xavier_uniform_(self.history_attention[2].weight)
        nn.init.xavier_uniform_(self.fusion_layer[0].weight)
        nn.init.xavier_uniform_(self.fusion_layer[3].weight)
        
        for attn_head in self.attention_heads:
            nn.init.xavier_uniform_(attn_head[0].weight)
            nn.init.xavier_uniform_(attn_head[2].weight)

    def forward(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        history_item_features: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        batch_size = user_features.size(0)
        num_items = item_features.size(0)
        
        user_proj = self.user_proj(user_features)
        item_proj = self.item_proj(item_features)
        
        user_expanded = user_proj.unsqueeze(1).expand(-1, num_items, -1)
        item_expanded = item_proj.unsqueeze(0).expand(batch_size, -1, -1)
        
        concat_features = torch.cat([user_expanded, item_expanded], dim=-1)
        
        attention_outputs = []
        attention_weights_list = []
        
        for attn_head in self.attention_heads:
            attn_scores = attn_head(concat_features)
            attn_weights = F.softmax(attn_scores, dim=1)
            
            weighted_item = item_proj.unsqueeze(0) * attn_weights
            attention_output = weighted_item.sum(dim=1)
            
            attention_outputs.append(attention_output)
            attention_weights_list.append(attn_weights)
        
        history_output = None
        history_attention_weights = None
        
        if history_item_features is not None:
            num_history_items = history_item_features.size(1)
            history_proj = self.item_proj(history_item_features.view(-1, self.item_feature_dim))
            history_proj = history_proj.view(batch_size, num_history_items, -1)
            
            user_expanded_history = user_proj.unsqueeze(1).expand(-1, num_history_items, -1)
            history_concat = torch.cat([user_expanded_history, history_proj], dim=-1)
            
            history_attn_scores = self.history_attention(history_concat)
            history_attn_weights = F.softmax(history_attn_scores, dim=1)
            
            weighted_history = history_proj * history_attn_weights
            history_output = weighted_history.sum(dim=1)
            history_attention_weights = history_attn_weights
        
        concat_output = torch.cat(attention_outputs + [history_output] if history_output is not None else attention_outputs, dim=-1)
        fused_output = self.fusion_layer(concat_output)
        
        attention_info = None
        if return_attention_weights:
            attention_info = {
                'user_item_attention': torch.stack(attention_weights_list, dim=1),
                'history_attention': history_attention_weights,
                'user_proj': user_proj,
                'item_proj': item_proj
            }
        
        return fused_output, attention_info


class TemporalHypergraphNet(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_feature_dim: int,
        item_feature_dim: int,
        hidden_dims: List[int] = [256, 128, 64],
        num_attention_heads: int = 4,
        hypergraph_attention_dim: int = 64,
        dropout: float = 0.5,
        use_co_attention: bool = True
    ):
        super(TemporalHypergraphNet, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.user_feature_dim = user_feature_dim
        self.item_feature_dim = item_feature_dim
        self.hidden_dims = hidden_dims
        self.num_attention_heads = num_attention_heads
        self.dropout = dropout
        self.use_co_attention = use_co_attention
        
        self.item_embeddings = nn.Parameter(
            torch.randn(num_items, item_feature_dim)
        )
        
        self.hypergraph_convs = nn.ModuleList()
        
        input_dim = user_feature_dim + item_feature_dim
        for hidden_dim in hidden_dims:
            self.hypergraph_convs.append(
                HypergraphConv(
                    in_channels=input_dim,
                    out_channels=hidden_dim,
                    attention_dim=hypergraph_attention_dim,
                    dropout=dropout
                )
            )
            input_dim = hidden_dim
        
        if use_co_attention:
            self.co_attention = UserItemCoAttention(
                user_feature_dim=hidden_dims[-1],
                item_feature_dim=hidden_dims[-1],
                hidden_dim=hidden_dims[-1],
                num_attention_heads=num_attention_heads,
                dropout=dropout
            )
            
            self.predictor = nn.Sequential(
                nn.Linear(hidden_dims[-1] * 2, hidden_dims[-1]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dims[-1], num_items)
            )
        else:
            self.predictor = nn.Sequential(
                nn.Linear(hidden_dims[-1], hidden_dims[-1]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dims[-1], num_items)
            )
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.item_embeddings)
        
        for layer in self.predictor:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def build_node_features(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor
    ) -> torch.Tensor:
        num_users = user_features.size(0)
        
        item_features = F.normalize(self.item_embeddings, dim=1)
        
        user_expanded = user_features.unsqueeze(1).expand(-1, self.num_items, -1)
        item_expanded = item_features.unsqueeze(0).expand(num_users, -1, -1)
        
        click_mask = click_history.unsqueeze(-1)
        weighted_item_features = item_expanded * click_mask
        
        user_item_combined = user_features
        
        node_features = []
        for user_id in range(num_users):
            user_feat = user_item_combined[user_id]
            node_features.append(user_feat)
        
        for item_id in range(self.num_items):
            item_feat = item_features[item_id]
            node_features.append(item_feat)
        
        return torch.stack(node_features)

    def forward(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        hyperedges: list,
        hyperedge_sizes: torch.Tensor,
        user_node_offset: int = 0,
        item_node_offset: int = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        if item_node_offset is None:
            item_node_offset = self.num_users
        
        node_features = self.build_node_features(user_features, click_history)
        
        attention_info = {}
        hyperedge_attention_info = []
        
        for conv in self.hypergraph_convs:
            node_features, he_attn = conv(
                node_features, 
                hyperedges, 
                hyperedge_sizes,
                return_attention=return_attention
            )
            if he_attn is not None:
                hyperedge_attention_info.append(he_attn)
        
        user_embeddings = node_features[user_node_offset:user_node_offset + self.num_users]
        item_embeddings_conv = node_features[item_node_offset:item_node_offset + self.num_items]
        
        if self.use_co_attention:
            co_attn_output, co_attn_info = self.co_attention(
                user_embeddings,
                item_embeddings_conv,
                return_attention_weights=return_attention
            )
            
            combined_features = torch.cat([user_embeddings, co_attn_output], dim=-1)
            logits = self.predictor(combined_features)
            
            if return_attention:
                attention_info = {
                    'hypergraph_attention': hyperedge_attention_info,
                    'co_attention': co_attn_info,
                    'user_embeddings': user_embeddings,
                    'item_embeddings': item_embeddings_conv
                }
        else:
            logits = self.predictor(user_embeddings)
            
            if return_attention:
                attention_info = {
                    'hypergraph_attention': hyperedge_attention_info,
                    'user_embeddings': user_embeddings,
                    'item_embeddings': item_embeddings_conv
                }
        
        return logits, attention_info if return_attention else None


class ContributionHeatmapGenerator:
    def __init__(
        self,
        num_users: int,
        num_items: int,
        figsize: Tuple[int, int] = (12, 8)
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.figsize = figsize

    def generate_user_item_heatmap(
        self,
        attention_weights: torch.Tensor,
        user_id: int,
        top_k_items: int = 20,
        title: str = None
    ) -> Tuple[plt.Figure, np.ndarray]:
        if attention_weights.dim() == 3:
            attention_weights = attention_weights.mean(dim=0)
        
        user_attention = attention_weights[user_id].cpu().detach().numpy()
        
        top_item_indices = np.argsort(user_attention)[-top_k_items:][::-1]
        top_attention_values = user_attention[top_item_indices]
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        heatmap_data = top_attention_values.reshape(1, -1)
        im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=top_attention_values.max())
        
        ax.set_yticks([0])
        ax.set_yticklabels([f'User {user_id}'])
        
        ax.set_xticks(np.arange(len(top_item_indices)))
        ax.set_xticklabels([f'Item {i}' for i in top_item_indices], rotation=45, ha='right')
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.3)
        cbar.set_label('Attention Weight', fontsize=10)
        
        if title is None:
            title = f'User-Item Contribution Heatmap (User {user_id}, Top {top_k_items} Items)'
        ax.set_title(title, fontsize=12, fontweight='bold')
        
        for i, val in enumerate(top_attention_values):
            ax.text(i, 0, f'{val:.4f}', ha='center', va='center', fontsize=8, color='black')
        
        plt.tight_layout()
        
        return fig, heatmap_data

    def generate_history_attention_heatmap(
        self,
        history_attention: torch.Tensor,
        user_id: int,
        history_item_ids: List[int],
        title: str = None
    ) -> Tuple[plt.Figure, np.ndarray]:
        user_history_attn = history_attention[user_id].cpu().detach().numpy().flatten()
        
        num_items = len(user_history_attn)
        if num_items == 0:
            return None, None
        
        fig, ax = plt.subplots(figsize=(max(8, num_items * 0.4), 3))
        
        heatmap_data = user_history_attn.reshape(1, -1)
        im = ax.imshow(heatmap_data, cmap='Blues', aspect='auto')
        
        ax.set_yticks([0])
        ax.set_yticklabels([f'User {user_id}'])
        
        if history_item_ids:
            display_labels = [f'Item {i}' for i in history_item_ids[:num_items]]
        else:
            display_labels = [f'Hist {i}' for i in range(num_items)]
        
        ax.set_xticks(np.arange(min(num_items, len(display_labels))))
        ax.set_xticklabels(display_labels[:num_items], rotation=45, ha='right')
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.5)
        cbar.set_label('History Attention Weight', fontsize=10)
        
        if title is None:
            title = f'History Item Contribution Heatmap (User {user_id})'
        ax.set_title(title, fontsize=12, fontweight='bold')
        
        for i, val in enumerate(user_history_attn):
            ax.text(i, 0, f'{val:.4f}', ha='center', va='center', fontsize=8, color='black')
        
        plt.tight_layout()
        
        return fig, heatmap_data

    def generate_comparison_heatmap(
        self,
        user_ids: List[int],
        attention_weights: torch.Tensor,
        num_items_to_show: int = 15,
        title: str = None
    ) -> Tuple[plt.Figure, np.ndarray]:
        if attention_weights.dim() == 3:
            attention_weights = attention_weights.mean(dim=0)
        
        num_users = len(user_ids)
        heatmap_matrix = []
        item_labels = []
        
        for user_id in user_ids:
            user_attn = attention_weights[user_id].cpu().detach().numpy()
            top_items = np.argsort(user_attn)[-num_items_to_show:]
            heatmap_matrix.append(user_attn[top_items])
            item_labels = [f'Item {i}' for i in top_items]
        
        heatmap_matrix = np.array(heatmap_matrix)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        im = ax.imshow(heatmap_matrix, cmap='YlGnBu', aspect='auto')
        
        ax.set_yticks(np.arange(num_users))
        ax.set_yticklabels([f'User {u}' for u in user_ids])
        
        ax.set_xticks(np.arange(num_items_to_show))
        ax.set_xticklabels(item_labels, rotation=45, ha='right')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attention Weight', fontsize=11)
        
        if title is None:
            title = 'Multi-User Item Attention Comparison'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        for i in range(num_users):
            for j in range(num_items_to_show):
                ax.text(j, i, f'{heatmap_matrix[i, j]:.3f}', 
                       ha='center', va='center', fontsize=7,
                       color='white' if heatmap_matrix[i, j] > 0.5 else 'black')
        
        plt.tight_layout()
        
        return fig, heatmap_matrix

    def save_heatmap(
        self,
        fig: plt.Figure,
        save_path: str,
        dpi: int = 150
    ):
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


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
