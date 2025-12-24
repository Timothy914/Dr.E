"""
Vector Quantization module for Dr.E framework.

Implements VQ-VAE style quantization with frozen LLM token embeddings as codebook.
This enables discrete token-level alignment between GNN embeddings and LLM token space.

Key features:
- Cosine similarity for token selection
- Temperature-based sampling for diversity during training
- Diversity penalty to avoid repetitive token selection
- Straight-through estimator for gradient flow
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_indices_by_cosine_similarity(z_flattened, embedding, temperature, 
                                      training=True, diversity_penalty=None):
    """
    Find nearest codebook entries using cosine similarity.
    
    Args:
        z_flattened: Input embeddings (batch_size, dim)
        embedding: Codebook embeddings (num_codes, dim)
        temperature: Sampling temperature (-1 for argmax, >0 for soft sampling)
        training: Whether in training mode
        diversity_penalty: Previously selected indices to penalize
        
    Returns:
        indices: Selected codebook indices (batch_size, 1)
    """
    # Normalize for cosine similarity
    z_norm = F.normalize(z_flattened, p=2, dim=1)
    embedding_norm = F.normalize(embedding, p=2, dim=1)
    
    # Compute cosine similarity
    cos_sim = torch.matmul(z_norm, embedding_norm.t())
    
    # Apply diversity penalty to encourage diverse token selection
    if diversity_penalty is not None:
        penalty_mask = torch.zeros_like(cos_sim)
        penalty_mask.scatter_(1, diversity_penalty, 0.5)
        cos_sim = cos_sim - penalty_mask
    
    if temperature > 0 and training:
        # Temperature-based sampling from top-k
        top_k = min(32, embedding.shape[0])
        values, top_indices = torch.topk(cos_sim, top_k, dim=1)
        
        # Apply temperature softmax
        probs = F.softmax(values / temperature, dim=1)
        
        # Sample from distribution
        sampled_idx = torch.multinomial(probs, num_samples=1)
        indices = torch.gather(top_indices, 1, sampled_idx)
    else:
        # Argmax selection for evaluation
        indices = torch.argmax(cos_sim, dim=1).unsqueeze(1)
    
    return indices


class VectorQuantizer(nn.Module):
    """
    Vector Quantizer using frozen LLM token embeddings as codebook.
    
    Based on VQ-VAE but with codebook initialized from LLM token embeddings
    for seamless integration with language models.
    """
    
    def __init__(self, dim, num_tokens, codebook, temperature, device):
        """
        Initialize Vector Quantizer.
        
        Args:
            dim: Embedding dimension
            num_tokens: List of number of tokens per view
            codebook: Pre-computed codebook embeddings from LLM
            temperature: Sampling temperature
            device: Computation device
        """
        super(VectorQuantizer, self).__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        self.temperature = temperature
        
        # Register codebook as buffer (frozen, not trainable)
        self.register_buffer('codebook', codebook)
        
        # Track recently selected indices for diversity
        self.recent_indices = None

    def forward(self, z, prev_indices=None):
        """
        Quantize input embeddings to nearest codebook entries.

        Implements VQ-VAE quantization: z (continuous) -> z_q (discrete)
        With straight-through estimator for gradient flow.
        
        Args:
            z: Input embeddings (batch_size, dim)
            prev_indices: Previously selected indices (for diversity penalty)
            
        Returns:
            z_q: Quantized embeddings (batch_size, dim)
            dist: One-hot distribution over codebook
            commit_loss: Commitment loss for training stability
        """
        z_flattened = z
        device = z.device
        
        # Find nearest codebook entries
        indices = get_indices_by_cosine_similarity(
            z_flattened, 
            self.codebook, 
            self.temperature,
            training=self.training,
            diversity_penalty=prev_indices
        )
        
        # Store for diversity tracking
        self.recent_indices = indices
        
        # Create one-hot distribution
        dist = torch.zeros(indices.shape[0], self.codebook.shape[0], device=device)
        dist.scatter_(1, indices, 1)
        
        # Get quantized vectors
        z_q = torch.matmul(dist, self.codebook).view(z_flattened.shape)
        
        # Commitment loss: ||z - sg[z_q]||^2
        commit_loss = torch.mean((z_q.detach() - z_flattened) ** 2)
        
        # Straight-through estimator
        z_q = z_flattened + (z_q - z_flattened).detach()
        
        return z_q, dist, commit_loss
    
    def get_codebook_indices(self, z):
        """Get codebook indices without full forward pass."""
        indices = get_indices_by_cosine_similarity(
            z, self.codebook, -1, training=False, diversity_penalty=None
        )
        return indices.squeeze(-1)
    
    def decode(self, indices):
        """Decode codebook indices to embeddings."""
        return self.codebook[indices]
