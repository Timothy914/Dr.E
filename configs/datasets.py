"""
Dataset configuration for Dr.E framework.

This module defines dataset-specific configurations including paths
to pre-computed node embeddings.
"""

from dataclasses import dataclass


@dataclass
class cora_dataset:
    """Cora dataset configuration."""
    dataset: str = "cora_dataset"
    feat_path: str = "datasets/cora/x_emb.pt"


@dataclass
class pubmed_dataset:
    """PubMed dataset configuration."""
    dataset: str = "pubmed_dataset"
    feat_path: str = "datasets/pubmed/x_emb.pt"


@dataclass
class ogbn_arxiv_dataset:
    """ogbn-arxiv dataset configuration."""
    dataset: str = "ogbn_arxiv_dataset"
    feat_path: str = "datasets/ogbn_arxiv/x_emb.pt"
