import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, degree
from typing import Optional, Tuple


class NormalizationMethods:
    @staticmethod
    def symmetric_normalization(
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
        
        row, col = edge_index
        deg = degree(row, num_nodes, dtype=edge_weight.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        return edge_index, norm

    @staticmethod
    def row_normalization(
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
        
        row, col = edge_index
        deg = degree(row, num_nodes, dtype=edge_weight.dtype)
        deg_inv = deg.pow(-1)
        deg_inv[deg_inv == float('inf')] = 0
        
        norm = deg_inv[row] * edge_weight
        return edge_index, norm

    @staticmethod
    def column_normalization(
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
        
        row, col = edge_index
        deg = degree(col, num_nodes, dtype=edge_weight.dtype)
        deg_inv = deg.pow(-1)
        deg_inv[deg_inv == float('inf')] = 0
        
        norm = edge_weight * deg_inv[col]
        return edge_index, norm

    @staticmethod
    def mean_aggregation(
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
        
        row, col = edge_index
        deg = degree(row, num_nodes, dtype=edge_weight.dtype)
        deg_inv = deg.pow(-1)
        deg_inv[deg_inv == float('inf')] = 0
        
        norm = deg_inv[row] * edge_weight
        return edge_index, norm

    @staticmethod
    def sum_aggregation(
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
        
        return edge_index, edge_weight

    @staticmethod
    def get_normalization(norm_type: str):
        normalization_methods = {
            'symmetric': NormalizationMethods.symmetric_normalization,
            'row': NormalizationMethods.row_normalization,
            'column': NormalizationMethods.column_normalization,
            'mean': NormalizationMethods.mean_aggregation,
            'sum': NormalizationMethods.sum_aggregation
        }
        
        if norm_type not in normalization_methods:
            raise ValueError(f"Unknown normalization type: {norm_type}. "
                           f"Available types: {list(normalization_methods.keys())}")
        
        return normalization_methods[norm_type]


class CustomGCNConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalization: str = 'symmetric',
        add_self_loops: bool = True,
        bias: bool = True
    ):
        super(CustomGCNConv, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization = normalization
        self.add_self_loops = add_self_loops
        
        self.lin = nn.Linear(in_channels, out_channels, bias=bias)
        self.norm_func = NormalizationMethods.get_normalization(normalization)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        if self.lin.bias is not None:
            nn.init.zeros_(self.lin.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        
        if self.add_self_loops:
            edge_index, edge_weight = add_self_loops(
                edge_index, edge_weight, num_nodes=num_nodes
            )
        
        edge_index, norm = self.norm_func(edge_index, num_nodes, edge_weight)
        
        x = self.lin(x)
        
        out = self.propagate(edge_index, x=x, norm=norm, num_nodes=num_nodes)
        
        return out

    def propagate(
        self,
        edge_index: torch.Tensor,
        x: torch.Tensor,
        norm: torch.Tensor,
        num_nodes: int
    ) -> torch.Tensor:
        row, col = edge_index
        
        x_j = x[col]
        
        if norm is not None:
            x_j = x_j * norm.view(-1, 1)
        
        out = torch.zeros(num_nodes, x_j.size(1), dtype=x_j.dtype, device=x_j.device)
        out = out.scatter_add(0, row.view(-1, 1).expand_as(x_j), x_j)
        
        return out

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, normalization={self.normalization})')


class MessagePassingAnalyzer:
    def __init__(self):
        self.message_stats = {}

    def analyze_message_passing(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        norm: torch.Tensor,
        normalization_type: str
    ) -> dict:
        row, col = edge_index
        
        num_edges = edge_index.size(1)
        num_nodes = x.size(0)
        
        avg_degree = num_edges / num_nodes
        norm_mean = norm.mean().item()
        norm_std = norm.std().item()
        norm_min = norm.min().item()
        norm_max = norm.max().item()
        
        x_col = x[col]
        x_col_normed = x_col * norm.view(-1, 1)
        
        message_mean = x_col_normed.mean().item()
        message_std = x_col_normed.std().item()
        
        stats = {
            'normalization_type': normalization_type,
            'num_edges': num_edges,
            'num_nodes': num_nodes,
            'avg_degree': avg_degree,
            'norm_mean': norm_mean,
            'norm_std': norm_std,
            'norm_min': norm_min,
            'norm_max': norm_max,
            'message_mean': message_mean,
            'message_std': message_std
        }
        
        if normalization_type not in self.message_stats:
            self.message_stats[normalization_type] = []
        self.message_stats[normalization_type].append(stats)
        
        return stats

    def get_comparison_stats(self) -> dict:
        comparison = {}
        
        for norm_type, stats_list in self.message_stats.items():
            if stats_list:
                avg_stats = {
                    key: sum(s[key] for s in stats_list if isinstance(s[key], (int, float))) / len(stats_list)
                    for key in stats_list[0].keys()
                    if isinstance(stats_list[0][key], (int, float))
                }
                avg_stats['normalization_type'] = norm_type
                avg_stats['num_iterations'] = len(stats_list)
                comparison[norm_type] = avg_stats
        
        return comparison
