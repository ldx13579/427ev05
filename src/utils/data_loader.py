import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict


class SocialNetworkDataGenerator:
    def __init__(
        self,
        num_users: int = 500,
        num_items: int = 100,
        avg_degree: int = 5,
        num_time_steps: int = 10,
        random_seed: int = 42
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.avg_degree = avg_degree
        self.num_time_steps = num_time_steps
        self.random_seed = random_seed
        np.random.seed(random_seed)

    def generate_user_features(self) -> np.ndarray:
        age = np.random.randint(18, 65, size=self.num_users)
        gender = np.random.randint(0, 2, size=self.num_users)
        activity_level = np.random.uniform(0, 1, size=self.num_users)
        preference_1 = np.random.uniform(0, 1, size=self.num_users)
        preference_2 = np.random.uniform(0, 1, size=self.num_users)
        
        features = np.column_stack([
            age / 65.0,
            gender,
            activity_level,
            preference_1,
            preference_2
        ])
        return features

    def generate_social_graph(self) -> Tuple[np.ndarray, np.ndarray]:
        edge_index = []
        edge_weights = []
        
        for i in range(self.num_users):
            num_connections = np.random.poisson(self.avg_degree)
            potential_friends = np.random.choice(
                [j for j in range(self.num_users) if j != i],
                size=min(num_connections, self.num_users - 1),
                replace=False
            )
            
            for friend in potential_friends:
                if [friend, i] not in edge_index and [i, friend] not in edge_index:
                    edge_index.append([i, friend])
                    edge_index.append([friend, i])
                    weight = np.random.uniform(0.3, 1.0)
                    edge_weights.extend([weight, weight])
        
        edge_index = np.array(edge_index).T
        edge_weights = np.array(edge_weights)
        
        return edge_index, edge_weights

    def generate_click_sequences(self, user_features: np.ndarray, edge_index: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        click_sequences = []
        next_clicks = []
        
        for t in range(self.num_time_steps):
            current_clicks = np.zeros((self.num_users, self.num_items), dtype=np.float32)
            
            for user_id in range(self.num_users):
                user_prefs = user_features[user_id]
                base_prob = user_prefs[2] * 0.3
                
                num_clicks = np.random.poisson(3)
                for _ in range(num_clicks):
                    item = np.random.choice(self.num_items, size=1)[0]
                    current_clicks[user_id, item] = 1.0
            
            click_sequences.append(current_clicks.copy())
            
            if t < self.num_time_steps - 1:
                next_click = np.zeros((self.num_users,), dtype=np.int64)
                for user_id in range(self.num_users):
                    user_prefs = user_features[user_id]
                    
                    neighbor_clicks = np.zeros(self.num_items)
                    if edge_index.shape[1] > 0:
                        neighbors = edge_index[1, edge_index[0] == user_id]
                        if len(neighbors) > 0:
                            for neighbor in neighbors:
                                neighbor_clicks += click_sequences[t][neighbor]
                            neighbor_clicks /= (len(neighbors) + 1e-8)
                    
                    item_scores = (
                        user_prefs[3] * np.random.uniform(0, 1, self.num_items) +
                        user_prefs[4] * np.random.uniform(0, 1, self.num_items) +
                        neighbor_clicks * 0.5
                    )
                    
                    if np.sum(current_clicks[user_id]) > 0:
                        clicked_items = np.where(current_clicks[user_id] > 0)[0]
                        for item in clicked_items:
                            item_scores[item] += 0.3
                    
                    next_click[user_id] = np.argmax(item_scores)
                
                next_clicks.append(next_click)
        
        return click_sequences, next_clicks

    def generate_dataset(self) -> Dict:
        user_features = self.generate_user_features()
        edge_index, edge_weights = self.generate_social_graph()
        click_sequences, next_clicks = self.generate_click_sequences(user_features, edge_index)
        
        return {
            'user_features': user_features,
            'edge_index': edge_index,
            'edge_weights': edge_weights,
            'click_sequences': click_sequences,
            'next_clicks': next_clicks,
            'num_users': self.num_users,
            'num_items': self.num_items,
            'num_time_steps': self.num_time_steps
        }


class DataPreprocessor:
    @staticmethod
    def prepare_graph_data(
        dataset: Dict,
        time_step: int,
        use_edge_weights: bool = False
    ) -> Data:
        user_features = torch.FloatTensor(dataset['user_features'])
        edge_index = torch.LongTensor(dataset['edge_index'])
        
        click_history = torch.FloatTensor(dataset['click_sequences'][time_step])
        combined_features = torch.cat([user_features, click_history], dim=1)
        
        if time_step < len(dataset['next_clicks']):
            next_click = torch.LongTensor(dataset['next_clicks'][time_step])
        else:
            next_click = None
        
        if use_edge_weights and dataset['edge_weights'] is not None:
            edge_attr = torch.FloatTensor(dataset['edge_weights']).unsqueeze(1)
        else:
            edge_attr = None
        
        data = Data(
            x=combined_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=next_click
        )
        
        return data

    @staticmethod
    def prepare_multi_time_step_data(
        dataset: Dict,
        start_time_step: int = 0,
        end_time_step: int = None,
        use_edge_weights: bool = False
    ) -> List[Data]:
        if end_time_step is None:
            end_time_step = len(dataset['click_sequences'])
        
        data_list = []
        for t in range(start_time_step, end_time_step):
            if t < len(dataset['click_sequences']):
                data = DataPreprocessor.prepare_graph_data(
                    dataset, t, use_edge_weights
                )
                data_list.append(data)
        
        return data_list

    @staticmethod
    def prepare_temporal_features(
        dataset: Dict,
        num_time_steps: int = None
    ) -> torch.Tensor:
        if num_time_steps is None:
            num_time_steps = len(dataset['click_sequences'])
        
        user_features = torch.FloatTensor(dataset['user_features'])
        num_users = dataset['num_users']
        num_items = dataset['num_items']
        
        temporal_features = []
        for t in range(num_time_steps):
            click_history = torch.FloatTensor(dataset['click_sequences'][t])
            combined = torch.cat([user_features, click_history], dim=1)
            temporal_features.append(combined)
        
        return torch.stack(temporal_features, dim=1)

    @staticmethod
    def split_users(
        num_users: int, 
        train_ratio: float = 0.7, 
        val_ratio: float = 0.15,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.arange(num_users)
        
        test_ratio = 1.0 - train_ratio - val_ratio
        val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
        
        train_indices, temp_indices = train_test_split(
            indices, 
            test_size=1 - train_ratio, 
            random_state=random_state
        )
        val_indices, test_indices = train_test_split(
            temp_indices, 
            test_size=1 - val_ratio_adjusted, 
            random_state=random_state
        )
        
        return train_indices, val_indices, test_indices

    @staticmethod
    def create_masks(num_users: int, train_indices: np.ndarray, val_indices: np.ndarray, test_indices: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        train_mask = torch.zeros(num_users, dtype=torch.bool)
        val_mask = torch.zeros(num_users, dtype=torch.bool)
        test_mask = torch.zeros(num_users, dtype=torch.bool)
        
        train_mask[train_indices] = True
        val_mask[val_indices] = True
        test_mask[test_indices] = True
        
        return train_mask, val_mask, test_mask
