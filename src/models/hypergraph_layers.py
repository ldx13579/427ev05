import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math


class HypergraphConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_attention: bool = True,
        attention_dim: int = 64,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super(HypergraphConv, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = attention_dim > 0
        self.attention_dim = attention_dim
        self.dropout = dropout
        
        self.node_to_hyperedge = nn.Linear(in_channels, out_channels, bias=bias)
        self.hyperedge_to_node = nn.Linear(out_channels, out_channels, bias=bias)
        
        if self.use_attention:
            self.attn_q = nn.Linear(out_channels, attention_dim)
            self.attn_k = nn.Linear(out_channels, attention_dim)
            self.attn_v = nn.Linear(out_channels, 1)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.node_to_hyperedge.weight)
        nn.init.xavier_uniform_(self.hyperedge_to_node.weight)
        
        if self.node_to_hyperedge.bias is not None:
            nn.init.zeros_(self.node_to_hyperedge.bias)
        if self.hyperedge_to_node.bias is not None:
            nn.init.zeros_(self.hyperedge_to_node.bias)
        
        if self.use_attention:
            nn.init.xavier_uniform_(self.attn_q.weight)
            nn.init.xavier_uniform_(self.attn_k.weight)
            nn.init.xavier_uniform_(self.attn_v.weight)
            if self.attn_q.bias is not None:
                nn.init.zeros_(self.attn_q.bias)
            if self.attn_k.bias is not None:
                nn.init.zeros_(self.attn_k.bias)
            if self.attn_v.bias is not None:
                nn.init.zeros_(self.attn_v.bias)

    def compute_attention_weights(
        self,
        node_features: torch.Tensor,
        hyperedge_indices: torch.Tensor,
        hyperedge_sizes: torch.Tensor
    ) -> torch.Tensor:
        num_nodes = node_features.size(0)
        num_hyperedges = hyperedge_sizes.size(0)
        
        node_features_proj = self.node_to_hyperedge(node_features)
        
        hyperedge_features = []
        for he_idx in range(num_hyperedges):
            node_indices = hyperedge_indices[he_idx]
            if len(node_indices) > 0:
                he_feat = node_features_proj[node_indices].sum(dim=0)
            else:
                he_feat = torch.zeros(self.out_channels, device=node_features.device)
            hyperedge_features.append(he_feat)
        
        hyperedge_features = torch.stack(hyperedge_features)
        
        q = self.attn_q(hyperedge_features)
        k = self.attn_k(node_features_proj)
        
        attention_weights = []
        for he_idx in range(num_hyperedges):
            node_indices = hyperedge_indices[he_idx]
            if len(node_indices) > 0:
                q_he = q[he_idx].unsqueeze(0)
                k_nodes = k[node_indices]
                attn_scores = q_he @ k_nodes.transpose(0, 1) / math.sqrt(self.attention_dim)
                attn_weights = F.softmax(attn_scores.squeeze(0), dim=0)
            else:
                attn_weights = torch.tensor([], device=node_features.device)
            attention_weights.append(attn_weights)
        
        return attention_weights, hyperedge_features

    def forward(
        self,
        x: torch.Tensor,
        hyperedge_indices: list,
        hyperedge_sizes: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        num_nodes = x.size(0)
        num_hyperedges = len(hyperedge_indices)
        
        if hyperedge_sizes is None:
            hyperedge_sizes = torch.tensor(
                [len(indices) for indices in hyperedge_indices],
                device=x.device
            )
        
        if self.use_attention:
            attention_weights, hyperedge_features = self.compute_attention_weights(
                x, hyperedge_indices, hyperedge_sizes
            )
            
            updated_node_features = torch.zeros(num_nodes, self.out_channels, device=x.device)
            
            for he_idx in range(num_hyperedges):
                node_indices = hyperedge_indices[he_idx]
                if len(node_indices) == 0:
                    continue
                
                node_feats = self.node_to_hyperedge(x[node_indices])
                attn = attention_weights[he_idx].unsqueeze(1)
                
                weighted_feats = node_feats * attn
                hyperedge_agg = weighted_feats.sum(dim=0)
                
                for i, node_idx in enumerate(node_indices):
                    updated_node_features[node_idx] += hyperedge_agg * attn[i]
        else:
            hyperedge_features = []
            for he_idx in range(num_hyperedges):
                node_indices = hyperedge_indices[he_idx]
                if len(node_indices) > 0:
                    node_feats = self.node_to_hyperedge(x[node_indices])
                    he_feat = node_feats.sum(dim=0)
                else:
                    he_feat = torch.zeros(self.out_channels, device=x.device)
                hyperedge_features.append(he_feat)
            hyperedge_features = torch.stack(hyperedge_features)
            
            updated_node_features = torch.zeros(num_nodes, self.out_channels, device=x.device)
            
            for he_idx in range(num_hyperedges):
                node_indices = hyperedge_indices[he_idx]
                if len(node_indices) == 0:
                    continue
                
                he_feat = hyperedge_features[he_idx]
                he_size = max(hyperedge_sizes[he_idx], 1)
                
                for node_idx in node_indices:
                    updated_node_features[node_idx] += he_feat / he_size
        
        output = self.hyperedge_to_node(updated_node_features)
        output = F.relu(output)
        output = F.dropout(output, p=self.dropout, training=self.training)
        
        attention_info = None
        if return_attention and self.use_attention:
            attention_info = {
                'weights': attention_weights,
                'hyperedge_features': hyperedge_features
            }
        
        return output, attention_info

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, use_attention={self.use_attention})')


class TemporalHypergraphBuilder:
    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_time_steps: int,
        user_feature_dim: int = 5
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.num_time_steps = num_time_steps
        self.user_feature_dim = user_feature_dim
        
        self.total_nodes = num_users + num_items
        
        self.user_node_offset = 0
        self.item_node_offset = num_users

    def build_temporal_hyperedges(
        self,
        click_sequences: list,
        window_size: int = 3,
        include_user_self: bool = True
    ) -> Dict[str, Any]:
        hyperedges = []
        hyperedge_types = []
        hyperedge_metadata = []
        
        for user_id in range(self.num_users):
            user_clicks = []
            for t in range(len(click_sequences)):
                clicked_items = click_sequences[t][user_id]
                clicked_item_ids = torch.where(clicked_items > 0)[0].tolist()
                user_clicks.append(clicked_item_ids)
            
            for start_t in range(max(0, len(click_sequences) - window_size)):
                end_t = min(start_t + window_size, len(click_sequences))
                
                clicked_items_in_window = set()
                for t in range(start_t, end_t):
                    for item_id in user_clicks[t]:
                        clicked_items_in_window.add(item_id)
                
                if len(clicked_items_in_window) > 0 or include_user_self:
                    hyperedge_nodes = []
                    
                    if include_user_self:
                        user_node = self.user_node_offset + user_id
                        hyperedge_nodes.append(user_node)
                    
                    for item_id in clicked_items_in_window:
                        item_node = self.item_node_offset + item_id
                        hyperedge_nodes.append(item_node)
                    
                    if len(hyperedge_nodes) >= 2:
                        hyperedges.append(hyperedge_nodes)
                        hyperedge_types.append('temporal_user_item')
                        hyperedge_metadata.append({
                            'user_id': user_id,
                            'start_time': start_t,
                            'end_time': end_t,
                            'num_clicks': len(clicked_items_in_window)
                        })
        
        cross_time_hyperedges = []
        for user_id in range(self.num_users):
            user_node = self.user_node_offset + user_id
            cross_time_nodes = [user_node]
            
            for t in range(len(click_sequences)):
                clicked_items = click_sequences[t][user_id]
                clicked_item_ids = torch.where(clicked_items > 0)[0].tolist()
                for item_id in clicked_item_ids:
                    item_node = self.item_node_offset + item_id
                    cross_time_nodes.append(item_node)
            
            if len(cross_time_nodes) >= 2:
                hyperedges.append(cross_time_nodes)
                hyperedge_types.append('cross_time_user')
                cross_time_hyperedges.append(len(hyperedges) - 1)
                hyperedge_metadata.append({
                    'user_id': user_id,
                    'type': 'cross_time',
                    'total_clicks': len(cross_time_nodes) - 1
                })
        
        hyperedge_sizes = torch.tensor(
            [len(he) for he in hyperedges],
            dtype=torch.long
        )
        
        return {
            'hyperedges': hyperedges,
            'hyperedge_types': hyperedge_types,
            'hyperedge_metadata': hyperedge_metadata,
            'hyperedge_sizes': hyperedge_sizes,
            'cross_time_hyperedges': cross_time_hyperedges,
            'num_nodes': self.total_nodes,
            'user_node_offset': self.user_node_offset,
            'item_node_offset': self.item_node_offset
        }

    def build_user_item_hyperedges_for_attention(
        self,
        click_sequences: list,
        target_time_step: int
    ) -> Dict[str, Any]:
        hyperedges = []
        hyperedge_user_ids = []
        hyperedge_item_ids = []
        
        for user_id in range(self.num_users):
            history_clicks = []
            for t in range(target_time_step + 1):
                if t < len(click_sequences):
                    clicked_items = click_sequences[t][user_id]
                    clicked_item_ids = torch.where(clicked_items > 0)[0].tolist()
                    for item_id in clicked_item_ids:
                        history_clicks.append((t, item_id))
            
            user_node = self.user_node_offset + user_id
            
            for item_id in range(self.num_items):
                hyperedge_nodes = [user_node]
                
                item_node = self.item_node_offset + item_id
                hyperedge_nodes.append(item_node)
                
                for (t, hist_item) in history_clicks:
                    hist_item_node = self.item_node_offset + hist_item
                    hyperedge_nodes.append(hist_item_node)
                
                hyperedges.append(hyperedge_nodes)
                hyperedge_user_ids.append(user_id)
                hyperedge_item_ids.append(item_id)
        
        hyperedge_sizes = torch.tensor(
            [len(he) for he in hyperedges],
            dtype=torch.long
        )
        
        return {
            'hyperedges': hyperedges,
            'hyperedge_user_ids': hyperedge_user_ids,
            'hyperedge_item_ids': hyperedge_item_ids,
            'hyperedge_sizes': hyperedge_sizes,
            'num_nodes': self.total_nodes
        }


class SparseUserGenerator:
    def __init__(
        self,
        num_users: int = 500,
        num_items: int = 100,
        sparsity_level: float = 0.8,
        num_time_steps: int = 10,
        random_seed: int = 42
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.sparsity_level = sparsity_level
        self.num_time_steps = num_time_steps
        self.random_seed = random_seed
        
        np.random.seed(random_seed)

    def generate_sparse_users(self) -> Tuple[np.ndarray, Dict]:
        user_activity = np.random.uniform(0, 1, size=self.num_users)
        
        sparse_threshold = np.percentile(user_activity, self.sparsity_level * 100)
        sparse_users_mask = user_activity < sparse_threshold
        
        user_indices = np.arange(self.num_users)
        sparse_user_indices = user_indices[sparse_users_mask]
        dense_user_indices = user_indices[~sparse_users_mask]
        
        return sparse_user_indices, {
            'dense_user_indices': dense_user_indices,
            'sparsity_level': self.sparsity_level,
            'num_sparse_users': len(sparse_user_indices),
            'num_dense_users': len(dense_user_indices)
        }

    def create_sparse_user_masks(
        self,
        num_users: int,
        sparse_user_indices: np.ndarray
    ) -> torch.Tensor:
        sparse_mask = torch.zeros(num_users, dtype=torch.bool)
        sparse_mask[sparse_user_indices] = True
        return sparse_mask
