"""
Dataset utilities for Dr.E framework.

This module handles loading and preprocessing of graph datasets including:
- Cora, PubMed, and ogbn-arxiv
- Conversion to DGL GraphBolt format
- Train/validation/test split creation
"""

from functools import partial
import pickle
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, LabelBinarizer
import torch
import dgl
import dgl.graphbolt as gb
import scipy.sparse as sp
from torch.utils.data import Dataset as TorchDataset
from ogb.nodeproppred import DglNodePropPredDataset
from datasets.cora_dataset import get_raw_text_cora, get_cora_casestudy
from datasets.pubmed_dataset import get_raw_text_pubmed


class CustomDGLDataset(TorchDataset):
    """Custom DGL dataset wrapper for PyG data objects."""
    
    def __init__(self, name, data):
        self.name = name
        self.data = data

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        data = self.data
        g = dgl.DGLGraph()
        
        if self.name in ['ogbn-arxiv', 'ogbn-products']:
            edge_index = data.edge_index.to_torch_sparse_coo_tensor().coalesce().indices()
        else:
            edge_index = data.edge_index
            
        g.add_nodes(data.num_nodes)
        g.add_edges(edge_index[0], edge_index[1])

        if data.edge_attr is not None:
            g.edata['feat'] = torch.FloatTensor(data.edge_attr)
            
        if self.name in ['ogbn-arxiv', 'ogbn-products']:
            g = dgl.to_bidirected(g)
            print(f"Converting to bidirected graph. Edges before self-loop: {g.number_of_edges()}")
            g = g.remove_self_loop().add_self_loop()
            print(f"Edges after self-loop: {g.number_of_edges()}")
            
        if data.x is not None:
            g.ndata['feat'] = torch.FloatTensor(data.x)
        g.ndata['label'] = torch.LongTensor(data.y)
        
        return g

    @property
    def train_mask(self):
        return self.pyg_data.train_mask

    @property
    def val_mask(self):
        return self.pyg_data.val_mask

    @property
    def test_mask(self):
        return self.pyg_data.test_mask


def load_pickle(filename):
    """Load object from pickle file."""
    with open(filename, "rb") as f:
        return pickle.load(f)


def binarize_labels(labels, sparse_output=False, return_classes=False):
    """
    Convert labels to binary label matrix.

    Supports both single-label and multi-label formats.

    Args:
        labels: Array of node labels
        sparse_output: Whether to return sparse matrix
        return_classes: Whether to return class names

    Returns:
        Binary label matrix, optionally with class names
    """
    if hasattr(labels[0], "__iter__"):
        binarizer = MultiLabelBinarizer(sparse_output=sparse_output)
    else:
        binarizer = LabelBinarizer(sparse_output=sparse_output)
    label_matrix = binarizer.fit_transform(labels).astype(np.float32)
    return (label_matrix, binarizer.classes_) if return_classes else label_matrix


class Dataset:
    """Container for graph dataset with splits."""
    
    def __init__(self, graph, feature, label, node_names, label_names, 
                 train_set, valid_set, test_set):
        self.graph = graph
        self.feature = feature
        self.label = label
        self.node_names = node_names
        self.label_names = label_names
        self.train_set = train_set
        self.valid_set = valid_set
        self.test_set = test_set


def get_cora_dataset(dataset_config):
    """
    Load and preprocess Cora dataset.
    
    Uses 60/20/20 split with fixed seed for reproducibility.
    """
    dataset, text = get_raw_text_cora(use_text=True, use_standard_split=False, seed=42)
    data = CustomDGLDataset('cora', dataset)
    graph = data[0]
    label = graph.ndata['label']
    train_mask = dataset.train_mask
    test_mask = dataset.test_mask
    valid_mask = dataset.val_mask
    num_nodes = graph.num_nodes()
    
    # Convert to GraphBolt format
    graph = gb.from_dglgraph(graph, is_homogeneous=True)
    feature = gb.TorchBasedFeatureStore([
        gb.OnDiskFeatureData(
            domain="node", name="feat", format="torch",
            path=dataset_config.feat_path, in_memory=True
        )
    ])
    
    train_idx = torch.tensor(np.array(range(num_nodes))[train_mask])
    test_idx = torch.tensor(np.array(range(num_nodes))[test_mask])
    valid_idx = torch.tensor(np.array(range(num_nodes))[valid_mask])
    
    node_names = np.array([t.split("Abstract: ")[0].strip()[len("Title: "):] for t in text])
    label_names = np.array([
        "Case Based", "Genetic Algorithms", "Neural Networks", 
        "Probabilistic Methods", "Reinforcement Learning", "Rule Learning", "Theory"
    ])
    
    train_set = gb.ItemSet((train_idx, label[train_mask]), ('seed_nodes', 'labels'))
    valid_set = gb.ItemSet((valid_idx, label[valid_mask]), ('seed_nodes', 'labels'))
    test_set = gb.ItemSet((test_idx, label[test_mask]), ('seed_nodes', 'labels'))
    
    return Dataset(graph, feature, label, node_names, label_names, train_set, valid_set, test_set)


def get_pubmed_dataset(dataset_config):
    """
    Load and preprocess PubMed dataset.
    
    Uses 60/20/20 split for train/validation/test.
    """
    dataset, text = get_raw_text_pubmed(use_text=True)
    data = CustomDGLDataset('pubmed', dataset)
    graph = data[0]
    label = graph.ndata['label']
    train_mask = dataset.train_mask
    test_mask = dataset.test_mask
    valid_mask = dataset.val_mask
    num_nodes = graph.num_nodes()
    
    # Convert to GraphBolt format
    graph = gb.from_dglgraph(graph, is_homogeneous=True)
    feature = gb.TorchBasedFeatureStore([
        gb.OnDiskFeatureData(
            domain="node", name="feat", format="torch",
            path=dataset_config.feat_path, in_memory=True
        )
    ])
    
    train_idx = torch.tensor(np.array(range(num_nodes))[train_mask])
    test_idx = torch.tensor(np.array(range(num_nodes))[test_mask])
    valid_idx = torch.tensor(np.array(range(num_nodes))[valid_mask])
    
    node_names = np.array([t.split("Abstract: ")[0].strip()[len("Title: "):] for t in text])
    label_names = np.array(["Diabetes Experimental", "Diabetes Type 1", "Diabetes Tape2"])
    
    train_set = gb.ItemSet((train_idx, label[train_mask]), ('seed_nodes', 'labels'))
    valid_set = gb.ItemSet((valid_idx, label[valid_mask]), ('seed_nodes', 'labels'))
    test_set = gb.ItemSet((test_idx, label[test_mask]), ('seed_nodes', 'labels'))
    
    return Dataset(graph, feature, label, node_names, label_names, train_set, valid_set, test_set)


def get_ogbn_arxiv_dataset(dataset_config):
    """
    Load and preprocess ogbn-arxiv dataset.
    
    Uses official OGB time-based split.
    """
    data = DglNodePropPredDataset(root='datasets', name='ogbn-arxiv')
    split_idx = data.get_idx_split()
    train_idx, valid_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
    
    graph, label = data[0]
    label = binarize_labels(np.array(label.flatten()))
    label = torch.LongTensor(label.argmax(axis=1))
    
    # Make graph bidirectional
    srcs, dsts = graph.all_edges()
    graph.add_edges(dsts, srcs)
    graph = graph.remove_self_loop().add_self_loop()
    
    # Convert to GraphBolt format
    graph = gb.from_dglgraph(graph, is_homogeneous=True)
    feature = gb.TorchBasedFeatureStore([
        gb.OnDiskFeatureData(
            domain="node", name="feat", format="torch",
            path=dataset_config.feat_path, in_memory=True
        )
    ])
    
    train_idx = torch.tensor(train_idx)
    test_idx = torch.tensor(test_idx)
    valid_idx = torch.tensor(valid_idx)
    
    # Load node and label mappings
    dict_nodeidx2title = load_pickle('datasets/ogbn_arxiv/mapping/dict_nodeidx2title.pkl')
    dict_labelid2arxivcategeory = load_pickle('datasets/ogbn_arxiv/mapping/dict_labelid2arxivcategeory.pkl')
    
    node_names = np.array(list(dict_nodeidx2title.values()))
    label_names = np.array(list(dict_labelid2arxivcategeory.values()))
    
    train_set = gb.ItemSet((train_idx, label[train_idx]), ('seed_nodes', 'labels'))
    valid_set = gb.ItemSet((valid_idx, label[valid_idx]), ('seed_nodes', 'labels'))
    test_set = gb.ItemSet((test_idx, label[test_idx]), ('seed_nodes', 'labels'))
    
    return Dataset(graph, feature, label, node_names, label_names, train_set, valid_set, test_set)


# Dataset preprocessing registry
DATASET_PREPROC = {
    "cora_dataset": partial(get_cora_dataset),
    "pubmed_dataset": partial(get_pubmed_dataset),
    "ogbn_arxiv_dataset": partial(get_ogbn_arxiv_dataset)
}


def get_preprocessed_dataset(dataset_config):
    """
    Get preprocessed dataset based on configuration.
    
    Args:
        dataset_config: Dataset configuration object
        
    Returns:
        Preprocessed Dataset object
    """
    if dataset_config.dataset not in DATASET_PREPROC:
        raise NotImplementedError(f"{dataset_config.dataset} is not implemented")

    return DATASET_PREPROC[dataset_config.dataset](dataset_config)
