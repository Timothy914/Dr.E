"""
PubMed dataset loader for Dr.E framework.

PubMed is a citation network dataset of scientific publications about diabetes.
Each paper is classified into one of 3 types of diabetes.

Dataset statistics:
- Nodes: 19,717
- Edges: 44,338
- Features: 500 (TF-IDF weighted word vectors)
- Classes: 3
"""

import numpy as np
import random
import torch
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
from sklearn.preprocessing import normalize
import json
import pandas as pd


def get_pubmed_casestudy(corrected=False):
    """
    Load PubMed dataset with 60/20/20 split.
    
    Args:
        corrected: If True, exclude mislabeled samples.
        
    Returns:
        data: PyG data object with splits
        data_pubid: PubMed paper IDs
    """
    _, data_X, data_Y, data_pubid, data_edges = parse_pubmed()
    data_X = normalize(data_X, norm="l1")

    # Load using PyG Planetoid
    data_name = 'pubmed'
    dataset = Planetoid('datasets', data_name, transform=T.NormalizeFeatures())
    data = dataset[0]

    # Replace with parsed data
    data.x = torch.tensor(data_X)
    data.edge_index = torch.tensor(data_edges)
    data.y = torch.tensor(data_Y)

    # Create 60/20/20 split
    node_id = np.arange(data.num_nodes)
    np.random.shuffle(node_id)

    data.train_id = np.sort(node_id[:int(data.num_nodes * 0.6)])
    data.val_id = np.sort(node_id[int(data.num_nodes * 0.6):int(data.num_nodes * 0.8)])
    data.test_id = np.sort(node_id[int(data.num_nodes * 0.8):])

    if corrected:
        is_mistake = np.loadtxt('pubmed_casestudy/pubmed_mistake.txt', dtype='bool')
        data.train_id = [i for i in data.train_id if not is_mistake[i]]
        data.val_id = [i for i in data.val_id if not is_mistake[i]]
        data.test_id = [i for i in data.test_id if not is_mistake[i]]

    data.train_mask = torch.tensor([x in data.train_id for x in range(data.num_nodes)])
    data.val_mask = torch.tensor([x in data.val_id for x in range(data.num_nodes)])
    data.test_mask = torch.tensor([x in data.test_id for x in range(data.num_nodes)])

    return data, data_pubid


def parse_pubmed():
    """
    Parse raw PubMed dataset files.
    
    Returns:
        data_A: Adjacency matrix
        data_X: Node features
        data_Y: Node labels
        data_pubid: PubMed paper IDs
        data_edges: Edge array (transposed)
    """
    path = 'datasets/pubmed/data/'

    n_nodes = 19717
    n_features = 500

    data_X = np.zeros((n_nodes, n_features), dtype='float32')
    data_Y = [None] * n_nodes
    data_pubid = [None] * n_nodes
    data_edges = []

    paper_to_index = {}
    feature_to_index = {}

    # Parse nodes
    with open(path + 'Pubmed-Diabetes.NODE.paper.tab', 'r') as node_file:
        # Skip headers
        node_file.readline()
        node_file.readline()

        k = 0
        for i, line in enumerate(node_file.readlines()):
            items = line.strip().split('\t')

            paper_id = items[0]
            data_pubid[i] = paper_id
            paper_to_index[paper_id] = i

            # Label is 1, 2, or 3 (convert to 0, 1, 2)
            label = int(items[1].split('=')[-1]) - 1
            data_Y[i] = label

            # Parse TF-IDF features
            features = items[2:-1]
            for feature in features:
                parts = feature.split('=')
                fname = parts[0]
                fvalue = float(parts[1])

                if fname not in feature_to_index:
                    feature_to_index[fname] = k
                    k += 1

                data_X[i, feature_to_index[fname]] = fvalue

    # Parse edges
    data_A = np.zeros((n_nodes, n_nodes), dtype='float32')

    with open(path + 'Pubmed-Diabetes.DIRECTED.cites.tab', 'r') as edge_file:
        # Skip headers
        edge_file.readline()
        edge_file.readline()

        for i, line in enumerate(edge_file.readlines()):
            items = line.strip().split('\t')

            tail = items[1].split(':')[-1]
            head = items[3].split(':')[-1]

            data_A[paper_to_index[tail], paper_to_index[head]] = 1.0
            data_A[paper_to_index[head], paper_to_index[tail]] = 1.0
            
            if head != tail:
                data_edges.append((paper_to_index[head], paper_to_index[tail]))
                data_edges.append((paper_to_index[tail], paper_to_index[head]))

    return data_A, data_X, data_Y, data_pubid, np.unique(data_edges, axis=0).transpose()


def get_raw_text_pubmed(use_text=False):
    """
    Load PubMed dataset with optional text information.
    
    Args:
        use_text: If True, load paper titles and abstracts.
        
    Returns:
        data: PyG data object
        text: List of paper text (title + abstract) or None
    """
    data, data_pubid = get_pubmed_casestudy()
    
    if not use_text:
        return data, None

    # Load paper metadata from JSON
    with open('datasets/pubmed/pubmed.json') as f:
        pubmed = json.load(f)
    
    df_pubmed = pd.DataFrame.from_dict(pubmed)

    AB = df_pubmed['AB'].fillna("")
    TI = df_pubmed['TI'].fillna("")
    
    text = []
    for ti, ab in zip(TI, AB):
        t = 'Title: ' + ti + '\n' + 'Abstract: ' + ab
        text.append(t)
    
    return data, text
