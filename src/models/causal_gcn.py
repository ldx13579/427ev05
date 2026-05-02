import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import math


class InstrumentalVariableSelector(nn.Module):
    def __init__(
        self,
        user_feature_dim: int,
        item_feature_dim: int,
        hidden_dim: int = 128,
        num_instruments: int = 3
    ):
        super(InstrumentalVariableSelector, self).__init__()
        
        self.user_feature_dim = user_feature_dim
        self.item_feature_dim = item_feature_dim
        self.hidden_dim = hidden_dim
        self.num_instruments = num_instruments
        
        self.instrument_encoder = nn.Sequential(
            nn.Linear(user_feature_dim + item_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.treatment_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.outcome_estimator = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.confounder_encoder = nn.Sequential(
            nn.Linear(user_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.causal_effect_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        click_indicator: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        num_users = user_features.size(0)
        num_items = item_features.size(0)
        
        user_expanded = user_features.unsqueeze(1).expand(-1, num_items, -1)
        item_expanded = item_features.unsqueeze(0).expand(num_users, -1, -1)
        
        concat_features = torch.cat([user_expanded, item_expanded], dim=-1)
        encoded = self.instrument_encoder(concat_features)
        
        treatment_pred = self.treatment_estimator(encoded)
        
        confounders = self.confounder_encoder(user_features)
        
        causal_scores = torch.zeros(num_users, num_items, device=user_features.device)
        
        for user_id in range(num_users):
            user_confounder = confounders[user_id].unsqueeze(0).expand(num_items, -1)
            user_encoded = encoded[user_id]
            
            concat_for_score = torch.cat([user_encoded, user_confounder], dim=-1)
            causal_scores[user_id] = self.causal_effect_scorer(concat_for_score).squeeze(-1)
        
        return {
            'treatment_pred': treatment_pred,
            'causal_scores': causal_scores,
            'confounders': confounders,
            'encoded_pairs': encoded
        }

    def estimate_causal_effect(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        click_indicator: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.forward(user_features, item_features, click_indicator)
        return outputs['causal_scores']


class BackdoorAdjustment(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        num_confounder_bins: int = 10
    ):
        super(BackdoorAdjustment, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_confounder_bins = num_confounder_bins
        
        self.confounder_embedder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_confounder_bins),
            nn.Softmax(dim=-1)
        )
        
        self.conditional_outcome = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            ) for _ in range(num_confounder_bins)
        ])

    def forward(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        treatment: torch.Tensor
    ) -> torch.Tensor:
        confounder_dist = self.confounder_embedder(user_features)
        
        num_users = user_features.size(0)
        num_items = item_features.size(0)
        
        adjusted_effects = torch.zeros(num_users, num_items, device=user_features.device)
        
        for bin_idx in range(self.num_confounder_bins):
            bin_weight = confounder_dist[:, bin_idx].unsqueeze(1)
            
            for item_idx in range(num_items):
                item_feat = item_features[item_idx].unsqueeze(0).expand(num_users, -1)
                concat_feat = torch.cat([user_features, item_feat], dim=-1)
                
                outcome_pred = self.conditional_outcome[bin_idx](concat_feat).squeeze(-1)
                adjusted_effects[:, item_idx] += outcome_pred * bin_weight.squeeze(1)
        
        return adjusted_effects

    def compute_average_treatment_effect(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor
    ) -> torch.Tensor:
        treatment_on = torch.ones(1, device=user_features.device)
        treatment_off = torch.zeros(1, device=user_features.device)
        
        effect_on = self.forward(user_features, item_features, treatment_on)
        effect_off = self.forward(user_features, item_features, treatment_off)
        
        return effect_on - effect_off


class CausalGCNConv(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_causal_scoring: bool = True,
        causal_threshold: float = 0.1,
        bias: bool = True
    ):
        super(CausalGCNConv, self).__init__(aggr='add')
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_causal_scoring = use_causal_scoring
        self.causal_threshold = causal_threshold
        
        self.lin = nn.Linear(in_channels, out_channels, bias=bias)
        
        if use_causal_scoring:
            self.causal_score_predictor = nn.Sequential(
                nn.Linear(in_channels * 2, in_channels),
                nn.ReLU(),
                nn.Linear(in_channels, 1),
                nn.Sigmoid()
            )
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        if self.lin.bias is not None:
            nn.init.zeros_(self.lin.bias)
        if self.use_causal_scoring:
            for layer in self.causal_score_predictor:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        causal_scores: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        num_nodes = x.size(0)
        
        x = self.lin(x)
        
        if self.use_causal_scoring and causal_scores is None:
            row, col = edge_index
            x_i = x[row]
            x_j = x[col]
            concat_features = torch.cat([x_i, x_j], dim=-1)
            causal_scores = self.causal_score_predictor(concat_features).squeeze(-1)
        
        if causal_scores is not None:
            causal_mask = causal_scores >= self.causal_threshold
            filtered_edge_index = edge_index[:, causal_mask]
            filtered_causal_scores = causal_scores[causal_mask]
            
            if filtered_edge_index.size(1) == 0:
                filtered_edge_index = edge_index
                filtered_causal_scores = torch.ones(edge_index.size(1), device=x.device)
            
            if edge_weight is not None:
                edge_weight = edge_weight[causal_mask] * filtered_causal_scores
            else:
                edge_weight = filtered_causal_scores
            
            edge_index = filtered_edge_index
        else:
            if edge_weight is None:
                edge_weight = torch.ones(edge_index.size(1), device=x.device)
        
        row, col = edge_index
        deg = degree(row, num_nodes, dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        
        out = self.propagate(edge_index, x=x, norm=norm)
        
        return out, causal_scores

    def message(self, x_j: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return norm.view(-1, 1) * x_j


class CausalGraphConstructor(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_feature_dim: int,
        item_feature_dim: int,
        hidden_dim: int = 128,
        causal_threshold: float = 0.1,
        use_backdoor_adjustment: bool = True
    ):
        super(CausalGraphConstructor, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.user_feature_dim = user_feature_dim
        self.item_feature_dim = item_feature_dim
        self.hidden_dim = hidden_dim
        self.causal_threshold = causal_threshold
        
        self.iv_selector = InstrumentalVariableSelector(
            user_feature_dim=user_feature_dim,
            item_feature_dim=item_feature_dim,
            hidden_dim=hidden_dim
        )
        
        if use_backdoor_adjustment:
            self.backdoor_adjustment = BackdoorAdjustment(
                feature_dim=user_feature_dim + item_feature_dim,
                hidden_dim=hidden_dim
            )
        else:
            self.backdoor_adjustment = None
        
        self.item_embeddings = nn.Parameter(
            torch.randn(num_items, item_feature_dim)
        )

    def build_debiased_graph(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        return_causal_scores: bool = False
    ) -> Dict[str, Any]:
        num_users = user_features.size(0)
        
        item_features = F.normalize(self.item_embeddings, dim=1)
        
        click_indicator = click_history
        
        iv_outputs = self.iv_selector(
            user_features, 
            item_features, 
            click_indicator
        )
        
        causal_scores = iv_outputs['causal_scores']
        
        user_edges = []
        item_edges = []
        causal_edge_scores = []
        
        if social_edge_index is not None:
            row, col = social_edge_index
            for i, (u1, u2) in enumerate(zip(row.tolist(), col.tolist())):
                user_feat_1 = user_features[u1]
                user_feat_2 = user_features[u2]
                
                concat_feat = torch.cat([user_feat_1, user_feat_2], dim=-1).unsqueeze(0)
                
                score = torch.sigmoid(
                    torch.matmul(concat_feat, concat_feat.transpose(-1, -2))
                ).mean()
                
                if score >= self.causal_threshold * 0.5:
                    user_edges.append([u1, u2])
                    causal_edge_scores.append(score)
        
        for user_id in range(num_users):
            user_clicks = click_history[user_id]
            clicked_items = torch.where(user_clicks > 0)[0].tolist()
            
            for item_id in clicked_items:
                causal_score = causal_scores[user_id, item_id]
                
                if causal_score >= self.causal_threshold:
                    user_node = user_id
                    item_node = self.num_users + item_id
                    
                    item_edges.append([user_node, item_node])
                    item_edges.append([item_node, user_node])
                    
                    causal_edge_scores.append(causal_score)
                    causal_edge_scores.append(causal_score)
        
        if len(item_edges) > 0:
            item_edge_index = torch.tensor(item_edges, dtype=torch.long).t().to(user_features.device)
        else:
            item_edge_index = torch.empty((2, 0), dtype=torch.long, device=user_features.device)
        
        if len(user_edges) > 0:
            social_edge_index_filtered = torch.tensor(user_edges, dtype=torch.long).t().to(user_features.device)
        else:
            social_edge_index_filtered = torch.empty((2, 0), dtype=torch.long, device=user_features.device)
        
        all_edge_index = torch.cat(
            [item_edge_index, social_edge_index_filtered], 
            dim=1
        ) if item_edge_index.size(1) > 0 or social_edge_index_filtered.size(1) > 0 else item_edge_index
        
        debiased_graph = {
            'edge_index': all_edge_index,
            'item_edge_index': item_edge_index,
            'social_edge_index_filtered': social_edge_index_filtered,
            'causal_scores': causal_scores,
            'causal_edge_scores': torch.tensor(causal_edge_scores, device=user_features.device) if causal_edge_scores else None,
            'iv_outputs': iv_outputs,
            'num_user_edges_kept': len(user_edges) // 2,
            'num_item_edges_kept': len(item_edges) // 2
        }
        
        if return_causal_scores:
            return debiased_graph, causal_scores
        
        return debiased_graph

    def forward(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        return self.build_debiased_graph(
            user_features=user_features,
            click_history=click_history,
            social_edge_index=social_edge_index
        )


class CausalGCNBehaviorPredictor(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_feature_dim: int,
        item_feature_dim: int,
        hidden_dims: List[int] = [256, 128, 64],
        causal_threshold: float = 0.1,
        dropout: float = 0.5,
        use_backdoor_adjustment: bool = True
    ):
        super(CausalGCNBehaviorPredictor, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.user_feature_dim = user_feature_dim
        self.item_feature_dim = item_feature_dim
        self.hidden_dims = hidden_dims
        self.causal_threshold = causal_threshold
        self.dropout = dropout
        
        self.graph_constructor = CausalGraphConstructor(
            num_users=num_users,
            num_items=num_items,
            user_feature_dim=user_feature_dim,
            item_feature_dim=item_feature_dim,
            hidden_dim=hidden_dims[0],
            causal_threshold=causal_threshold,
            use_backdoor_adjustment=use_backdoor_adjustment
        )
        
        self.convs = nn.ModuleList()
        
        input_dim = user_feature_dim + item_feature_dim
        for hidden_dim in hidden_dims:
            self.convs.append(
                CausalGCNConv(
                    in_channels=input_dim,
                    out_channels=hidden_dim,
                    use_causal_scoring=True,
                    causal_threshold=causal_threshold
                )
            )
            input_dim = hidden_dim
        
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[-1], num_items)
        )
        
        self.item_embeddings = nn.Parameter(
            torch.randn(num_items, item_feature_dim)
        )
        
        self._cached_graph = None
        self._cached_causal_scores = None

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
        social_edge_index: Optional[torch.Tensor] = None,
        rebuild_graph: bool = True,
        return_causal_info: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        if rebuild_graph or self._cached_graph is None:
            self._cached_graph = self.graph_constructor(
                user_features=user_features,
                click_history=click_history,
                social_edge_index=social_edge_index
            )
        
        graph = self._cached_graph
        edge_index = graph['edge_index']
        
        node_features = self.build_node_features(user_features, click_history)
        
        h = node_features
        causal_scores_list = []
        
        for conv in self.convs:
            h, conv_causal_scores = conv(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if conv_causal_scores is not None:
                causal_scores_list.append(conv_causal_scores)
        
        user_embeddings = h[:self.num_users]
        
        logits = self.predictor(user_embeddings)
        
        causal_info = None
        if return_causal_info:
            causal_info = {
                'graph': graph,
                'causal_scores': graph.get('causal_scores'),
                'conv_causal_scores': causal_scores_list,
                'user_embeddings': user_embeddings
            }
        
        return logits, causal_info

    def get_cached_graph(self) -> Optional[Dict]:
        return self._cached_graph

    def reset_cache(self):
        self._cached_graph = None
        self._cached_causal_scores = None
