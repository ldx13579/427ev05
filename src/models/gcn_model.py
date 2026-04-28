import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from .gcn_layers import CustomGCNConv, MessagePassingAnalyzer


class GCNBehaviorPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: List[int],
        out_channels: int,
        dropout: float = 0.5,
        normalization: str = 'symmetric',
        add_self_loops: bool = True
    ):
        super(GCNBehaviorPredictor, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.normalization = normalization
        self.add_self_loops = add_self_loops
        
        self.convs = nn.ModuleList()
        self.convs.append(
            CustomGCNConv(
                in_channels,
                hidden_channels[0],
                normalization=normalization,
                add_self_loops=add_self_loops
            )
        )
        
        for i in range(1, len(hidden_channels)):
            self.convs.append(
                CustomGCNConv(
                    hidden_channels[i-1],
                    hidden_channels[i],
                    normalization=normalization,
                    add_self_loops=add_self_loops
                )
            )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels[-1], hidden_channels[-1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels[-1], out_channels)
        )
        
        self.message_analyzer = MessagePassingAnalyzer()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
        analyze_message: bool = False
    ) -> torch.Tensor:
        h = x
        
        for i, conv in enumerate(self.convs):
            if analyze_message and i == 0:
                num_nodes = h.size(0)
                from torch_geometric.utils import add_self_loops
                if conv.add_self_loops:
                    temp_edge_index, temp_edge_weight = add_self_loops(
                        edge_index, edge_weight, num_nodes=num_nodes
                    )
                else:
                    temp_edge_index, temp_edge_weight = edge_index, edge_weight
                
                _, temp_norm = conv.norm_func(temp_edge_index, num_nodes, temp_edge_weight)
                
                self.message_analyzer.analyze_message_passing(
                    h, temp_edge_index, temp_norm, self.normalization
                )
            
            h = conv(h, edge_index, edge_weight)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        embeddings = h
        logits = self.classifier(h)
        
        if return_embeddings:
            return logits, embeddings
        
        return logits

    def get_message_stats(self) -> dict:
        return self.message_analyzer.get_comparison_stats()

    def reset_analyzer(self):
        self.message_analyzer = MessagePassingAnalyzer()

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}('
                f'in_channels={self.in_channels}, '
                f'hidden_channels={self.hidden_channels}, '
                f'out_channels={self.out_channels}, '
                f'normalization={self.normalization})')


class MultiLayerGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dims: List[int],
        out_channels: int,
        dropout: float = 0.5,
        normalization: str = 'symmetric',
        add_self_loops: bool = True
    ):
        super(MultiLayerGCN, self).__init__()
        
        self.layers = nn.ModuleList()
        
        prev_dim = in_channels
        for hidden_dim in hidden_dims:
            self.layers.append(
                CustomGCNConv(
                    prev_dim,
                    hidden_dim,
                    normalization=normalization,
                    add_self_loops=add_self_loops
                )
            )
            prev_dim = hidden_dim
        
        self.classifier = nn.Linear(prev_dim, out_channels)
        self.dropout = dropout
        self.normalization = normalization

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        return self.classifier(x)


class GCNWithAttention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int = 1,
        dropout: float = 0.5,
        normalization: str = 'symmetric'
    ):
        super(GCNWithAttention, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.dropout = dropout
        self.normalization = normalization
        
        self.gcn_conv = CustomGCNConv(
            in_channels,
            hidden_channels,
            normalization=normalization,
            add_self_loops=True
        )
        
        self.attention_heads = nn.ModuleList()
        for _ in range(num_heads):
            self.attention_heads.append(
                nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels // 2),
                    nn.Tanh(),
                    nn.Linear(hidden_channels // 2, 1)
                )
            )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * num_heads, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.gcn_conv(x, edge_index, edge_weight)
        h = F.relu(h)
        
        attention_outputs = []
        for attn_head in self.attention_heads:
            attn_weights = attn_head(h)
            attn_weights = F.softmax(attn_weights, dim=0)
            attended_h = h * attn_weights
            attention_outputs.append(attended_h)
        
        combined = torch.cat(attention_outputs, dim=-1)
        logits = self.classifier(combined)
        
        return logits


class EnsembleGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        normalizations: List[str],
        dropout: float = 0.5
    ):
        super(EnsembleGCN, self).__init__()
        
        self.models = nn.ModuleList()
        self.normalizations = normalizations
        
        for norm in normalizations:
            model = GCNBehaviorPredictor(
                in_channels=in_channels,
                hidden_channels=[hidden_channels, hidden_channels // 2],
                out_channels=out_channels,
                dropout=dropout,
                normalization=norm
            )
            self.models.append(model)
        
        self.ensemble_weights = nn.Parameter(
            torch.ones(len(normalizations)) / len(normalizations)
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        all_logits = []
        
        for model in self.models:
            logits = model(x, edge_index, edge_weight)
            all_logits.append(logits)
        
        weights = F.softmax(self.ensemble_weights, dim=0)
        
        weighted_logits = sum(
            w * logit for w, logit in zip(weights, all_logits)
        )
        
        return weighted_logits

    def get_normalization_weights(self) -> dict:
        weights = F.softmax(self.ensemble_weights, dim=0).detach().cpu().numpy()
        return {norm: float(weights[i]) for i, norm in enumerate(self.normalizations)}


class TemporalAggregator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        aggregator_type: str = 'gru',
        num_layers: int = 1,
        dropout: float = 0.5
    ):
        super(TemporalAggregator, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.aggregator_type = aggregator_type
        self.num_layers = num_layers
        self.dropout = dropout
        
        if aggregator_type == 'gru':
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=False
            )
        elif aggregator_type == 'lstm':
            self.rnn = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=False
            )
        elif aggregator_type == 'attention':
            self.attention_weights = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1)
            )
            self.rnn = None
        elif aggregator_type == 'mean':
            self.rnn = None
        else:
            raise ValueError(
                f"Unknown aggregator type: {aggregator_type}. "
                f"Available types: ['gru', 'lstm', 'attention', 'mean']"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return x
        
        batch_size, seq_len, feat_dim = x.shape
        
        if self.aggregator_type in ['gru', 'lstm']:
            output, _ = self.rnn(x)
            return output[:, -1, :]
        
        elif self.aggregator_type == 'attention':
            attn_scores = self.attention_weights(x)
            attn_weights = F.softmax(attn_scores, dim=1)
            weighted_sum = torch.sum(x * attn_weights, dim=1)
            return weighted_sum
        
        elif self.aggregator_type == 'mean':
            return torch.mean(x, dim=1)
        
        else:
            return x[:, -1, :]


class TemporalGCNBehaviorPredictor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: List[int],
        out_channels: int,
        temporal_hidden_dim: int = 64,
        aggregator_type: str = 'gru',
        num_rnn_layers: int = 1,
        dropout: float = 0.5,
        normalization: str = 'symmetric',
        add_self_loops: bool = True
    ):
        super(TemporalGCNBehaviorPredictor, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.temporal_hidden_dim = temporal_hidden_dim
        self.aggregator_type = aggregator_type
        self.num_rnn_layers = num_rnn_layers
        self.dropout = dropout
        self.normalization = normalization
        self.add_self_loops = add_self_loops
        
        self.convs = nn.ModuleList()
        self.convs.append(
            CustomGCNConv(
                in_channels,
                hidden_channels[0],
                normalization=normalization,
                add_self_loops=add_self_loops
            )
        )
        
        for i in range(1, len(hidden_channels)):
            self.convs.append(
                CustomGCNConv(
                    hidden_channels[i-1],
                    hidden_channels[i],
                    normalization=normalization,
                    add_self_loops=add_self_loops
                )
            )
        
        self.temporal_aggregator = TemporalAggregator(
            input_dim=hidden_channels[-1],
            hidden_dim=temporal_hidden_dim,
            aggregator_type=aggregator_type,
            num_layers=num_rnn_layers,
            dropout=dropout
        )
        
        classifier_input_dim = (
            temporal_hidden_dim 
            if aggregator_type in ['gru', 'lstm'] 
            else hidden_channels[-1]
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, classifier_input_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_input_dim, out_channels)
        )
        
        self.message_analyzer = MessagePassingAnalyzer()

    def _forward_single_step(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        analyze_message: bool = False
    ) -> torch.Tensor:
        h = x
        
        for i, conv in enumerate(self.convs):
            if analyze_message and i == 0:
                num_nodes = h.size(0)
                from torch_geometric.utils import add_self_loops
                if conv.add_self_loops:
                    temp_edge_index, temp_edge_weight = add_self_loops(
                        edge_index, edge_weight, num_nodes=num_nodes
                    )
                else:
                    temp_edge_index, temp_edge_weight = edge_index, edge_weight
                
                _, temp_norm = conv.norm_func(temp_edge_index, num_nodes, temp_edge_weight)
                
                self.message_analyzer.analyze_message_passing(
                    h, temp_edge_index, temp_norm, self.normalization
                )
            
            h = conv(h, edge_index, edge_weight)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        return h

    def forward(
        self,
        data_list: List[Any],
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
        analyze_message: bool = False
    ) -> torch.Tensor:
        if isinstance(data_list, torch.Tensor):
            if data_list.dim() == 3:
                seq_len = data_list.size(1)
                all_embeddings = []
                
                for t in range(seq_len):
                    x_t = data_list[:, t, :]
                    if edge_index is None:
                        raise ValueError("edge_index must be provided when using tensor input")
                    
                    h_t = self._forward_single_step(
                        x_t, edge_index, edge_weight, 
                        analyze_message=analyze_message and t == 0
                    )
                    all_embeddings.append(h_t)
                
                temporal_features = torch.stack(all_embeddings, dim=1)
                aggregated = self.temporal_aggregator(temporal_features)
                logits = self.classifier(aggregated)
                
                if return_embeddings:
                    return logits, aggregated
                return logits
            else:
                h = self._forward_single_step(
                    data_list, edge_index, edge_weight, analyze_message
                )
                logits = self.classifier(h)
                if return_embeddings:
                    return logits, h
                return logits
        
        elif isinstance(data_list, list):
            all_embeddings = []
            
            for t, data in enumerate(data_list):
                x_t = data.x
                edge_idx_t = data.edge_index
                edge_w_t = data.edge_attr.squeeze(1) if data.edge_attr is not None else None
                
                h_t = self._forward_single_step(
                    x_t, edge_idx_t, edge_w_t,
                    analyze_message=analyze_message and t == 0
                )
                all_embeddings.append(h_t)
            
            temporal_features = torch.stack(all_embeddings, dim=1)
            aggregated = self.temporal_aggregator(temporal_features)
            logits = self.classifier(aggregated)
            
            if return_embeddings:
                return logits, aggregated
            return logits
        
        else:
            raise TypeError(f"Unsupported input type: {type(data_list)}")

    def get_message_stats(self) -> dict:
        return self.message_analyzer.get_comparison_stats()

    def reset_analyzer(self):
        self.message_analyzer = MessagePassingAnalyzer()

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}('
                f'in_channels={self.in_channels}, '
                f'hidden_channels={self.hidden_channels}, '
                f'out_channels={self.out_channels}, '
                f'aggregator_type={self.aggregator_type}, '
                f'normalization={self.normalization})')
