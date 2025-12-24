"""
Cora dataset loader for Dr.E framework.

Cora is a citation network dataset where nodes represent papers and edges
represent citations between papers. Each paper is classified into one of
7 research topics.

Dataset statistics:
- Nodes: 2,708
- Edges: 5,429
- Features: 1,433 (bag-of-words)
- Classes: 7
"""

import numpy as np
import torch
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T


def get_cora_casestudy(use_standard_split=False, seed=42):
    """
    Load Cora dataset with configurable data splits.
    
    Args:
        use_standard_split: If True, use standard Planetoid split (140/500/1000).
                           If False, use 60/20/20 split.
        seed: Random seed for reproducible splits.
        
    Returns:
        data: PyG data object with node features, edges, labels, and masks
        data_citeid: Array of paper citation IDs
    """
    data_X, data_Y, data_citeid, data_edges = parse_cora()

    # Load data using PyG's Planetoid
    data_name = 'cora'
    dataset = Planetoid('datasets', data_name, transform=T.NormalizeFeatures())
    data = dataset[0]
    data.x = torch.tensor(data_X).float()
    data.edge_index = torch.tensor(data_edges).long()
    data.y = torch.tensor(data_Y).long()
    data.num_nodes = len(data_Y)

    if use_standard_split:
        # Use standard Planetoid split (140 train / 500 val / 1000 test)
        planetoid_data = dataset[0]
        data.train_mask = planetoid_data.train_mask
        data.val_mask = planetoid_data.val_mask
        data.test_mask = planetoid_data.test_mask
        data.train_id = np.where(data.train_mask.numpy())[0]
        data.val_id = np.where(data.val_mask.numpy())[0]
        data.test_id = np.where(data.test_mask.numpy())[0]
        print(f"Using standard Planetoid split: train={len(data.train_id)}, val={len(data.val_id)}, test={len(data.test_id)}")
    else:
        # 60/20/20 split with fixed seed for reproducibility
        rng = np.random.RandomState(seed)
        node_id = np.arange(data.num_nodes)
        rng.shuffle(node_id)

        data.train_id = np.sort(node_id[:int(data.num_nodes * 0.6)])
        data.val_id = np.sort(node_id[int(data.num_nodes * 0.6):int(data.num_nodes * 0.8)])
        data.test_id = np.sort(node_id[int(data.num_nodes * 0.8):])

        data.train_mask = torch.tensor([x in data.train_id for x in range(data.num_nodes)])
        data.val_mask = torch.tensor([x in data.val_id for x in range(data.num_nodes)])
        data.test_mask = torch.tensor([x in data.test_id for x in range(data.num_nodes)])
        print(f"Using 60/20/20 split (seed={seed}): train={len(data.train_id)}, val={len(data.val_id)}, test={len(data.test_id)}")

    return data, data_citeid


def parse_cora():
    """
    Parse raw Cora dataset files.
    
    Returns:
        data_X: Node features
        data_Y: Node labels
        data_citeid: Paper IDs
        data_edges: Edge array (transposed)
    """
    path = 'datasets/cora/cora'
    idx_features_labels = np.genfromtxt(f"{path}.content", dtype=np.dtype(str))
    data_X = idx_features_labels[:, 1:-1].astype(np.float32)
    labels = idx_features_labels[:, -1]
    
    class_map = {
        x: i for i, x in enumerate([
            'Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
            'Probabilistic_Methods', 'Reinforcement_Learning', 'Rule_Learning', 'Theory'
        ])
    }
    data_Y = np.array([class_map[l] for l in labels])
    data_citeid = idx_features_labels[:, 0]
    
    idx = np.array(data_citeid, dtype=np.dtype(str))
    idx_map = {j: i for i, j in enumerate(idx)}
    
    edges_unordered = np.genfromtxt(f"{path}.cites", dtype=np.dtype(str))
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten()))).reshape(edges_unordered.shape)
    data_edges = np.array(edges[~(edges == None).max(1)], dtype='int')
    
    # Make edges bidirectional
    data_edges = np.vstack((data_edges, np.fliplr(data_edges)))
    
    return data_X, data_Y, data_citeid, np.unique(data_edges, axis=0).transpose()


def get_raw_text_cora(use_text=False, use_standard_split=False, seed=42):
    """
    Load Cora dataset with optional text information.
    
    Args:
        use_text: If True, load paper titles and abstracts.
        use_standard_split: If True, use standard Planetoid split.
        seed: Random seed for reproducible split.
        
    Returns:
        data: PyG data object
        text: List of paper text (title + abstract) or None
    """
    data, data_citeid = get_cora_casestudy(use_standard_split=use_standard_split, seed=seed)
    
    if not use_text:
        return data, None

    # Load paper metadata
    with open('datasets/cora/mccallum/cora/papers') as f:
        lines = f.readlines()
    
    pid_filename = {}
    for line in lines:
        pid = line.split('\t')[0]
        fn = line.split('\t')[1]
        pid_filename[pid] = fn

    # Extract title and abstract for each paper
    path = 'datasets/cora/mccallum/cora/extractions/'
    text = []
    for pid in data_citeid:
        fn = pid_filename[pid]
        with open(path + fn) as f:
            lines = f.read().splitlines()

        ti, ab = "", ""
        for line in lines:
            if 'Title:' in line:
                ti = line
            if 'Abstract:' in line:
                ab = line
        text.append(ti + '\n' + ab)
    
    return data, text
