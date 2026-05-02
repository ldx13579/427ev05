import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import math
import scipy.stats as stats
from scipy import linalg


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

    def compute_first_stage_f_statistic(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        click_indicator: torch.Tensor,
        instruments: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        num_users = user_features.size(0)
        num_items = item_features.size(0)
        
        user_expanded = user_features.unsqueeze(1).expand(-1, num_items, -1)
        item_expanded = item_features.unsqueeze(0).expand(num_users, -1, -1)
        
        concat_features = torch.cat([user_expanded, item_expanded], dim=-1)
        encoded = self.instrument_encoder(concat_features)
        
        treatment_true = click_indicator.float()
        treatment_pred = self.treatment_estimator(encoded).squeeze(-1)
        
        if instruments is None:
            instruments = encoded.mean(dim=-1, keepdim=False)
        
        treatment_flat = treatment_true.reshape(-1)
        instruments_flat = instruments.reshape(-1, instruments.size(-1)) if instruments.dim() > 2 else instruments.reshape(-1, 1)
        
        n = treatment_flat.size(0)
        k = instruments_flat.size(1)
        
        X = torch.cat([
            torch.ones(n, 1, device=treatment_flat.device),
            instruments_flat
        ], dim=1)
        y = treatment_flat
        
        try:
            XtX = X.t() @ X
            Xty = X.t() @ y
            
            beta_hat = torch.linalg.solve(XtX, Xty)
            y_hat = X @ beta_hat
            residuals = y - y_hat
            
            tss = ((y - y.mean()) ** 2).sum()
            rss = (residuals ** 2).sum()
            r_squared = 1 - rss / (tss + 1e-10)
            
            k_params = X.size(1)
            df_resid = n - k_params
            df_model = k_params - 1
            
            mse_model = rss / df_resid if df_resid > 0 else 1.0
            msr_model = (tss - rss) / df_model if df_model > 0 else 0.0
            
            f_statistic = msr_model / (mse_model + 1e-10)
            
            if df_model > 0 and df_resid > 0:
                p_value = 1 - stats.f.cdf(f_statistic.cpu().item(), df_model, df_resid)
            else:
                p_value = 1.0
            
            weak_instrument_threshold = 10.0
            is_weak_instrument = f_statistic.item() < weak_instrument_threshold
            
            return {
                'f_statistic': f_statistic.item(),
                'r_squared': r_squared.item(),
                'p_value': p_value,
                'df_model': df_model,
                'df_resid': df_resid,
                'is_weak_instrument': is_weak_instrument,
                'weak_instrument_threshold': weak_instrument_threshold,
                'n_observations': n
            }
            
        except Exception as e:
            return {
                'f_statistic': 0.0,
                'r_squared': 0.0,
                'p_value': 1.0,
                'error': str(e),
                'is_weak_instrument': True
            }

    def compute_overidentification_test(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        click_indicator: torch.Tensor,
        outcome: Optional[torch.Tensor] = None,
        num_instruments: int = 3
    ) -> Dict[str, Any]:
        num_users = user_features.size(0)
        num_items = item_features.size(0)
        
        user_expanded = user_features.unsqueeze(1).expand(-1, num_items, -1)
        item_expanded = item_features.unsqueeze(0).expand(num_users, -1, -1)
        
        concat_features = torch.cat([user_expanded, item_expanded], dim=-1)
        encoded = self.instrument_encoder(concat_features)
        
        treatment_true = click_indicator.float()
        treatment_pred = self.treatment_estimator(encoded).squeeze(-1)
        
        if outcome is None:
            outcome = treatment_true
        
        if num_instruments > encoded.size(-1):
            num_instruments = encoded.size(-1)
        
        instrument_indices = torch.randperm(encoded.size(-1))[:num_instruments]
        instruments = encoded[..., instrument_indices]
        
        n = num_users * num_items
        
        treatment_flat = treatment_true.reshape(-1)
        outcome_flat = outcome.reshape(-1)
        instruments_flat = instruments.reshape(-1, num_instruments)
        
        num_exog = 1
        num_instruments_actual = num_instruments
        num_endog = 1
        
        overid_df = num_instruments_actual - num_endog
        
        if overid_df <= 0:
            return {
                'hansen_j_statistic': 0.0,
                'p_value': 1.0,
                'df': 0,
                'message': 'Not enough instruments for overidentification test (need more instruments than endogenous variables)',
                'can_test': False
            }
        
        try:
            X = torch.cat([
                torch.ones(n, 1, device=treatment_flat.device),
                treatment_flat.reshape(-1, 1)
            ], dim=1)
            y = outcome_flat
            
            XtX = X.t() @ X
            Xty = X.t() @ y
            beta_2sls = torch.linalg.solve(XtX, Xty)
            
            residuals = y - X @ beta_2sls
            
            Z = torch.cat([
                torch.ones(n, 1, device=treatment_flat.device),
                instruments_flat
            ], dim=1)
            
            ZtZ = Z.t() @ Z
            ZtZ_inv = torch.linalg.inv(ZtZ + 1e-6 * torch.eye(ZtZ.size(0), device=ZtZ.device))
            
            Pz = Z @ ZtZ_inv @ Z.t()
            
            sigma_squared = (residuals ** 2).mean()
            
            hansen_j = (residuals.t() @ Pz @ residuals) / (sigma_squared + 1e-10)
            hansen_j = hansen_j.item()
            
            p_value = 1 - stats.chi2.cdf(hansen_j, overid_df)
            
            return {
                'hansen_j_statistic': hansen_j,
                'p_value': p_value,
                'df': overid_df,
                'num_instruments': num_instruments_actual,
                'num_endogenous': num_endog,
                'can_test': True,
                'valid_instruments_at_5_pct': p_value > 0.05,
                'valid_instruments_at_10_pct': p_value > 0.10
            }
            
        except Exception as e:
            return {
                'hansen_j_statistic': 0.0,
                'p_value': 1.0,
                'df': 0,
                'error': str(e),
                'can_test': False
            }

    def filter_weak_instruments(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
        click_indicator: torch.Tensor,
        f_threshold: float = 10.0,
        per_user_test: bool = True
    ) -> Dict[str, Any]:
        if per_user_test:
            num_users = user_features.size(0)
            num_items = item_features.size(0)
            
            user_validity = []
            valid_user_indices = []
            weak_user_indices = []
            
            for user_id in range(num_users):
                user_feat_single = user_features[user_id].unsqueeze(0)
                click_single = click_indicator[user_id].unsqueeze(0)
                
                f_test_result = self.compute_first_stage_f_statistic(
                    user_features=user_feat_single,
                    item_features=item_features,
                    click_indicator=click_single
                )
                
                is_valid = not f_test_result.get('is_weak_instrument', True)
                
                user_validity.append({
                    'user_id': user_id,
                    'f_statistic': f_test_result.get('f_statistic', 0.0),
                    'p_value': f_test_result.get('p_value', 1.0),
                    'is_valid': is_valid
                })
                
                if is_valid:
                    valid_user_indices.append(user_id)
                else:
                    weak_user_indices.append(user_id)
            
            return {
                'user_validity': user_validity,
                'valid_user_indices': valid_user_indices,
                'weak_user_indices': weak_user_indices,
                'num_valid_users': len(valid_user_indices),
                'num_weak_users': len(weak_user_indices),
                'f_threshold': f_threshold
            }
        else:
            f_test_result = self.compute_first_stage_f_statistic(
                user_features=user_features,
                item_features=item_features,
                click_indicator=click_indicator
            )
            
            is_valid = not f_test_result.get('is_weak_instrument', True)
            
            return {
                'global_f_statistic': f_test_result.get('f_statistic', 0.0),
                'is_valid': is_valid,
                'f_test_result': f_test_result
            }


class ProxyConfounderGenerator(nn.Module):
    def __init__(
        self,
        num_time_periods: int = 10,
        num_device_types: int = 5,
        num_location_types: int = 10,
        embedding_dim: int = 32
    ):
        super(ProxyConfounderGenerator, self).__init__()
        
        self.num_time_periods = num_time_periods
        self.num_device_types = num_device_types
        self.num_location_types = num_location_types
        self.embedding_dim = embedding_dim
        
        self.time_embedding = nn.Embedding(num_time_periods, embedding_dim)
        self.device_embedding = nn.Embedding(num_device_types, embedding_dim)
        self.location_embedding = nn.Embedding(num_location_types, embedding_dim)
        
        self.confounder_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU()
        )
        
        self._initialize_proxies()

    def _initialize_proxies(self):
        self.time_proxy_cache = None
        self.device_proxy_cache = None
        self.location_proxy_cache = None

    def generate_time_proxy(
        self,
        num_samples: int,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        if self.time_proxy_cache is not None and len(self.time_proxy_cache) >= num_samples:
            return self.time_proxy_cache[:num_samples]
        
        time_indices = torch.randint(
            0, self.num_time_periods,
            (num_samples,),
            device=device
        )
        
        time_proxy = self.time_embedding(time_indices)
        self.time_proxy_cache = time_proxy
        
        return time_proxy

    def generate_device_proxy(
        self,
        num_samples: int,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        device_probs = torch.tensor([0.4, 0.3, 0.2, 0.05, 0.05], device=device)
        device_probs = device_probs[:self.num_device_types]
        device_probs = device_probs / device_probs.sum()
        
        device_indices = torch.multinomial(
            device_probs,
            num_samples,
            replacement=True
        )
        
        device_proxy = self.device_embedding(device_indices)
        
        return device_proxy

    def generate_location_proxy(
        self,
        num_samples: int,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        location_indices = torch.randint(
            0, self.num_location_types,
            (num_samples,),
            device=device
        )
        
        location_proxy = self.location_embedding(location_indices)
        
        return location_proxy

    def generate_all_proxies(
        self,
        num_samples: int,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        time_proxy = self.generate_time_proxy(num_samples, device)
        device_proxy = self.generate_device_proxy(num_samples, device)
        location_proxy = self.generate_location_proxy(num_samples, device)
        
        combined_proxies = torch.cat([time_proxy, device_proxy, location_proxy], dim=-1)
        
        encoded_confounders = self.confounder_encoder(combined_proxies)
        
        return encoded_confounders

    def get_proxy_features(
        self,
        num_samples: int,
        device: Optional[torch.device] = None
    ) -> Dict[str, torch.Tensor]:
        return {
            'time_proxy': self.generate_time_proxy(num_samples, device),
            'device_proxy': self.generate_device_proxy(num_samples, device),
            'location_proxy': self.generate_location_proxy(num_samples, device),
            'combined_proxy': self.generate_all_proxies(num_samples, device)
        }


class SensitivityAnalyzer:
    def __init__(
        self,
        model: nn.Module,
        proxy_generator: ProxyConfounderGenerator
    ):
        self.model = model
        self.proxy_generator = proxy_generator

    def analyze_sensitivity(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        labels: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        num_sensitivity_runs: int = 5,
        device: Optional[torch.device] = None
    ) -> Dict[str, Any]:
        num_users = user_features.size(0)
        
        base_predictions = []
        perturbed_predictions = []
        causal_scores_list = []
        
        for run_idx in range(num_sensitivity_runs):
            proxy_features = self.proxy_generator.generate_all_proxies(num_users, device)
            
            user_features_perturbed = user_features + 0.1 * proxy_features[:, :user_features.size(-1)]
            
            with torch.no_grad():
                try:
                    logits, causal_info = self.model(
                        user_features=user_features_perturbed,
                        click_history=click_history,
                        social_edge_index=social_edge_index,
                        return_causal_info=True
                    )
                    
                    predictions = logits.argmax(dim=-1)
                    base_predictions.append(predictions.cpu().numpy())
                    
                    if causal_info is not None and 'causal_scores' in causal_info:
                        causal_scores_list.append(causal_info['causal_scores'].cpu().numpy())
                        
                except Exception as e:
                    print(f"Sensitivity run {run_idx} error: {e}")
                    continue
        
        if len(base_predictions) > 1:
            predictions_array = np.array(base_predictions)
            
            prediction_variance = predictions_array.var(axis=0)
            prediction_mean = predictions_array.mean(axis=0)
            
            agreement_rates = []
            for i in range(predictions_array.shape[1]):
                user_preds = predictions_array[:, i]
                unique, counts = np.unique(user_preds, return_counts=True)
                max_agreement = counts.max() / len(user_preds)
                agreement_rates.append(max_agreement)
            
            sensitivity_metrics = {
                'prediction_variance_mean': float(prediction_variance.mean()),
                'prediction_variance_std': float(prediction_variance.std()),
                'agreement_rate_mean': float(np.mean(agreement_rates)),
                'agreement_rate_std': float(np.std(agreement_rates)),
                'min_agreement_rate': float(np.min(agreement_rates)),
                'max_agreement_rate': float(np.max(agreement_rates)),
                'num_runs': num_sensitivity_runs,
                'num_users_analyzed': num_users
            }
            
            if len(causal_scores_list) > 0:
                causal_scores_array = np.array(causal_scores_list)
                causal_score_variance = causal_scores_array.var(axis=0)
                
                sensitivity_metrics.update({
                    'causal_score_variance_mean': float(causal_score_variance.mean()),
                    'causal_score_variance_std': float(causal_score_variance.std())
                })
            
            return sensitivity_metrics
        
        return {
            'error': 'Not enough valid runs for sensitivity analysis',
            'num_runs': len(base_predictions)
        }

    def analyze_confounder_strength(
        self,
        user_features: torch.Tensor,
        click_history: torch.Tensor,
        labels: torch.Tensor,
        social_edge_index: Optional[torch.Tensor] = None,
        confounder_strengths: List[float] = [0.0, 0.1, 0.2, 0.3, 0.5],
        device: Optional[torch.device] = None
    ) -> Dict[str, Any]:
        num_users = user_features.size(0)
        
        strength_results = {}
        
        for strength in confounder_strengths:
            proxy_features = self.proxy_generator.generate_all_proxies(num_users, device)
            
            confounder_contribution = strength * proxy_features[:, :user_features.size(-1)]
            user_features_with_confounder = user_features + confounder_contribution
            
            with torch.no_grad():
                try:
                    logits, causal_info = self.model(
                        user_features=user_features_with_confounder,
                        click_history=click_history,
                        social_edge_index=social_edge_index,
                        return_causal_info=True
                    )
                    
                    predictions = logits.argmax(dim=-1)
                    accuracy = (predictions == labels).float().mean().item()
                    
                    if strength == 0.0:
                        base_accuracy = accuracy
                    
                    strength_results[strength] = {
                        'accuracy': accuracy,
                        'strength': strength
                    }
                    
                    if causal_info is not None and 'graph' in causal_info:
                        graph = causal_info['graph']
                        strength_results[strength].update({
                            'num_user_edges': graph.get('num_user_edges_kept', 0),
                            'num_item_edges': graph.get('num_item_edges_kept', 0)
                        })
                        
                except Exception as e:
                    strength_results[strength] = {
                        'error': str(e),
                        'strength': strength
                    }
        
        if 0.0 in strength_results and 'base_accuracy' in locals():
            for strength in confounder_strengths:
                if strength > 0 and strength in strength_results and 'accuracy' in strength_results[strength]:
                    current_acc = strength_results[strength]['accuracy']
                    strength_results[strength]['accuracy_drop'] = base_accuracy - current_acc
                    strength_results[strength]['relative_drop'] = (
                        (base_accuracy - current_acc) / (base_accuracy + 1e-10)
                    )
        
        return {
            'strength_results': strength_results,
            'confounder_strengths_tested': confounder_strengths
        }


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
