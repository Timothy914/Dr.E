"""
Dr.E Model Architecture.

This module implements the main Dr.E (Dual-Level Residual with Embedding) model,
which combines Graph Neural Networks with Large Language Models for text-attributed
graph learning through vector quantization.

Key components:
- InterLayerResidualSAGE: Custom SAGEConv with inter-layer residual connections
- DRE: Main model class integrating GNN, VQ, and LLM
"""

import torch
import torch.nn as nn
from torch.functional import F
from transformers import AutoTokenizer, LlamaForCausalLM
import dgl
from dgl.nn.pytorch.conv import SAGEConv
from models.vq import VectorQuantizer


def read_words(filename):
    """Read word list from file."""
    words = []
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            word = line.strip()
            words.append(word)
    return words


class Output:
    """Container for model outputs."""
    def __init__(self, loss, preds, commit_loss=0):
        self.loss = loss
        self.preds = preds
        self.commit_loss = commit_loss


def prepare_llm_batch(llm, num_views, num_tokens, feats, q_views, dist_views, 
                      words, labels, node_names, label_names, tokenizer, is_eval=False):
    """
    Prepare input batch for LLM inference.
    
    Constructs prompts with multi-view quantized embeddings and node features
    for the LLM to perform node classification.
    
    Args:
        llm: The language model
        num_views: Number of GNN views
        num_tokens: List of token counts per view
        feats: Node feature embeddings
        q_views: Quantized embeddings per view
        dist_views: Distance distributions per view
        words: Codebook word list
        labels: Ground truth labels
        node_names: Node names/titles
        label_names: Class label names
        tokenizer: LLM tokenizer
        is_eval: Whether in evaluation mode
        
    Returns:
        batch_input: Embedded input tensor
        batch_label: Label tensor for training
        attn_mask: Attention mask
    """
    input_token = []
    label_token = []
    text_views = []
    
    # Convert quantized embeddings to text tokens
    for i in range(num_views):
        text_view = []
        ids_view = torch.stack(
            [(dist_views[i][j] == 1).nonzero()[:, 1] for j in range(num_tokens[i])], dim=1
        )
        for k in range(ids_view.shape[0]):
            text_view.append([words[d] for d in ids_view[k, :].cpu()])
        text_views.append(text_view)
    
    # Construct prompts
    for i in range(len(labels)):
        if not is_eval:
            # Training prompt with answer
            prompt = (
                f"<User>: Given a paper, we need to classify the paper among \"{', '.join(label_names)}\". "
                f"With the paper's "
            )
            for j in range(num_views):
                prompt += f"{j+1}-hop information being \"{', '.join(text_views[j][i])}\", "
            prompt += f"feature being:  [PRECOMPUTED_EMBEDDING],"
            prompt += f" the paper should be classified as <Assistant>: {label_names[labels[i]]}"
            input_token.append(torch.tensor(tokenizer.encode(prompt) + [tokenizer.eos_token_id]))
        else:
            # Evaluation prompt without answer
            prompt = (
                f"<User>: Given a paper, we need to classify the paper among \"{', '.join(label_names)}\". "
                f"With the paper's "
            )
            for j in range(num_views):
                prompt += f"{j+1}-hop information being \"{', '.join(text_views[j][i])}\", "
            prompt += f"feature being:  [PRECOMPUTED_EMBEDDING],"
            prompt += f" the paper should be classified as <Assistant>:"
            print(prompt)
            input_token.append(torch.tensor(tokenizer.encode(prompt)))
        label_token.append(torch.tensor(tokenizer.encode(label_names[labels[i]])[1:] + [tokenizer.eos_token_id]))
    
    # Pad sequences
    max_len = max(tensor.shape[0] for tensor in input_token)
    padded_input = []
    padded_label = []
    for tensor in input_token:
        padding = max_len - tensor.shape[0]
        padded_input.append(F.pad(tensor, (padding, 0), value=tokenizer.pad_token_id))
    for tensor in label_token:
        padding = max_len - tensor.shape[0]
        padded_label.append(F.pad(tensor, (padding, 0), value=-100))
    
    input_ids = torch.stack(padded_input, dim=0)
    batch_label = torch.stack(padded_label, dim=0)
    attn_mask = input_ids.ne(tokenizer.pad_token_id).to(dtype=input_ids.dtype)
    
    # Replace special token with actual embeddings
    special_id = tokenizer.convert_tokens_to_ids("[PRECOMPUTED_EMBEDDING]")
    device = llm.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    batch_input = llm.get_input_embeddings()(input_ids)
    for i in range(len(labels)):
        indices = torch.where(input_ids[i] == special_id)
        batch_input[i][indices[0]] = feats[i].to(batch_input.dtype)
    
    return batch_input, batch_label, attn_mask


class InterLayerResidualSAGE(nn.Module):
    """
    Custom SAGE layer with Inter-Layer Residual mechanism (Equation 7 from paper).
    
    Implements: h^{t+1}_v = σ(W^t · CONCAT(h^t_v + POOL({z^t_{v,k}}), h^t_N(v)))
    
    The key insight is that we add the pooled quantized embeddings to h_v
    BEFORE the aggregation step, not after.
    """
    
    def __init__(self, in_dim, out_dim, aggregator_type='mean'):
        super().__init__()
        self.fc_self = nn.Linear(in_dim, out_dim, bias=True)
        self.fc_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.aggregator_type = aggregator_type
        
    def forward(self, block, h, pooled_residual=None):
        """
        Forward pass with optional inter-layer residual.
        
        Args:
            block: DGL block for message passing
            h: Node features (src_nodes, hidden_dim)
            pooled_residual: Pooled quantized embeddings for dst nodes
        
        Returns:
            Updated node features for dst nodes
        """
        with block.local_scope():
            h_src = h
            h_dst = h[:block.number_of_dst_nodes()]
            
            # Inter-Layer Residual: Add pooled quantized embeddings (Equation 7)
            if pooled_residual is not None:
                h_dst = h_dst + pooled_residual
            
            block.srcdata['h'] = h_src
            block.dstdata['h'] = h_dst
            
            # Aggregate neighbor features
            block.update_all(
                dgl.function.copy_u('h', 'm'),
                dgl.function.mean('m', 'neigh')
            )
            h_neigh = block.dstdata['neigh']
            
            # Linear transformation: fc_self(h_v) + fc_neigh(h_N(v))
            h_out = self.fc_self(h_dst) + self.fc_neigh(h_neigh)
            
            return h_out


class DRE(nn.Module):
    """
    Dr.E: Dual-Level Residual with Embedding for Graph-LLM Alignment.
    
    This model integrates:
    1. GNN encoder with inter-layer residual connections
    2. Vector quantization for discrete token alignment
    3. LLM decoder with LoRA fine-tuning
    
    The dual-level residual mechanism includes:
    - Intra-Layer Residual: K codes per view via residual quantization
    - Inter-Layer Residual: Pooled quantized embeddings across GNN layers
    """
    
    def __init__(self, train_config, bnb_config, dataset):
        super().__init__()
        self.train_config = train_config
        self.num_views = train_config.num_views
        self.num_tokens = train_config.num_tokens
        self.node_names = dataset.node_names
        self.label_names = dataset.label_names

        # GNN configuration
        self.gnn_input_dim = train_config.gnn_input_dim
        self.hidden_dims = train_config.gnn_hidden_dims
        self.norm_type = train_config.gnn_norm_type
        if train_config.gnn_activation == 'relu':
            self.activation = F.relu
        self.gnn_dropout = nn.Dropout(train_config.gnn_dropout)
        self.drop_edge_rate = getattr(train_config, 'drop_edge_rate', 0.0)
        self.label_smoothing = getattr(train_config, 'label_smoothing', 0.0)
        
        # Build GNN layers with Inter-Layer Residual support
        self.gnn = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # First layer: input_dim -> hidden_dim
        self.gnn.append(InterLayerResidualSAGE(
            self.gnn_input_dim, self.hidden_dims[0], aggregator_type='mean'
        ))
        if self.norm_type == 'layer':
            self.norms.append(nn.LayerNorm(self.hidden_dims[0]))
        elif self.norm_type == 'batch':
            self.norms.append(nn.BatchNorm1d(self.hidden_dims[0]))
        else:
            self.norms.append(nn.Identity())
            
        # Subsequent layers
        for i in range(len(self.hidden_dims) - 1):
            self.gnn.append(InterLayerResidualSAGE(
                self.hidden_dims[i], self.hidden_dims[i + 1], aggregator_type='mean'
            ))
            if self.norm_type == 'layer':
                self.norms.append(nn.LayerNorm(self.hidden_dims[i + 1]))
            elif self.norm_type == 'batch':
                self.norms.append(nn.BatchNorm1d(self.hidden_dims[i + 1]))
            else:
                self.norms.append(nn.Identity())
        
        # Input projection for first layer residual
        self.input_proj = nn.Linear(self.gnn_input_dim, self.hidden_dims[0])
        
        # Load codebook from LLM token embeddings
        self.codebook = torch.load(train_config.codebook_path).to(train_config.device)
        self.words = read_words(train_config.word_path)
        
        # Vector Quantization module
        vq_temp = getattr(train_config, 'vq_temperature', 0.5)
        self.vq = VectorQuantizer(
            dim=self.codebook.size(1),
            num_tokens=train_config.num_tokens,
            codebook=self.codebook,
            temperature=vq_temp,
            device=train_config.device
        )
        
        # LLM initialization
        self.llm = LlamaForCausalLM.from_pretrained(
            train_config.llm_path,
            quantization_config=bnb_config,
            use_cache=None,
            attn_implementation="sdpa" if train_config.use_fast_kernels else None,
            device_map="auto" if train_config.quantization else None,
            torch_dtype=torch.float16 if train_config.use_fp16 else torch.bfloat16,
            local_files_only=True,
        )
        
        # Tokenizer setup
        self.tokenizer = AutoTokenizer.from_pretrained(train_config.llm_path, local_files_only=True)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        special_token = "[PRECOMPUTED_EMBEDDING]"
        self.tokenizer.add_tokens(special_token)

        # Resize embeddings if needed
        if len(self.tokenizer) > self.llm.get_input_embeddings().weight.shape[0]:
            print("WARNING: Resizing the embedding matrix to match the tokenizer vocab size.")
            self.llm.resize_token_embeddings(len(self.tokenizer))

        # Auxiliary loss modules
        self.feat_rec = nn.Linear(self.codebook.size(1) * self.num_views, self.gnn_input_dim)
        self.label_rec = nn.Linear(self.codebook.size(1) * self.num_views, len(dataset.label_names))
        
        # Edge predictor for adjacency reconstruction loss
        self.edge_predictor = nn.Sequential(
            nn.Linear(self.hidden_dims[-1] * 2, self.hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(self.hidden_dims[-1], 1),
            nn.Sigmoid()
        )

    def forward(self, batch, is_eval=False):
        """
        Forward pass of Dr.E model.
        
        Args:
            batch: GraphBolt minibatch containing node features, blocks, and labels
            is_eval: Whether in evaluation mode
            
        Returns:
            Output object containing loss, predictions, and commitment loss
        """
        h = batch.node_features["feat"]
        blocks = batch.blocks
        labels = batch.labels
        q_views = []
        dist_views = []
        
        # Get final destination nodes
        final_dst_nodes = blocks[-1].dstnodes()
        num_final_dst = len(final_dst_nodes)
        og_feats = h[:num_final_dst]
        total_commit_loss = 0.0
        
        if is_eval:
            print(blocks[0].srcdata['_ID'][final_dst_nodes])

        # Project input features for first layer residual
        h_proj = self.input_proj(h[:num_final_dst])
        prev_pooled_q = None

        # GNN forward pass with Multi-View and Dual-Level Residual
        for i, (layer, norm, block) in enumerate(zip(self.gnn, self.norms, blocks)):
            q_view = []
            dist_view = []
            
            # DropEdge regularization
            if self.training and self.drop_edge_rate > 0:
                num_edges = block.num_edges()
                if num_edges > 0:
                    keep_mask = torch.rand(num_edges, device=block.device) > self.drop_edge_rate
                    if keep_mask.sum() > 0:
                        edge_ids = torch.arange(num_edges, device=block.device, dtype=torch.int32)[keep_mask]
                        block = dgl.edge_subgraph(block, edge_ids, relabel_nodes=False, store_ids=False)
            
            num_dst = block.number_of_dst_nodes()
            
            # Prepare inter-layer residual
            if i == 0:
                pooled_residual = None
            else:
                pooled_residual = torch.zeros(
                    num_dst, prev_pooled_q.shape[1], 
                    device=prev_pooled_q.device, dtype=prev_pooled_q.dtype
                )
                pooled_residual[:num_final_dst] = prev_pooled_q
            
            # GNN layer forward
            h = layer(block, h, pooled_residual)
            h = norm(h)
            
            if i != self.num_views - 1:
                h = self.gnn_dropout(h)
                h = self.activation(h)
            
            # Multi-view extraction
            h_view = h[:num_final_dst]
            
            # Intra-Layer Residual Quantization (Equations 5-6)
            residual = h_view.clone()
            prev_indices = None
            for j in range(self.num_tokens[i]):
                q, dist, commit_loss = self.vq(residual, prev_indices)
                q_view.append(q)
                dist_view.append(dist)
                total_commit_loss += commit_loss
                residual = residual - q  # Equation 6
                prev_indices = self.vq.recent_indices
            
            q_views.append(q_view)
            dist_views.append(dist_view)
            
            # Update pooled_q for next layer's inter-layer residual
            prev_pooled_q = torch.stack(q_view, dim=0).mean(dim=0)
        
        # Final node features
        feats = h[:num_final_dst]

        # LLM inference
        node_names = self.node_names[blocks[0].srcdata[dgl.NID][final_dst_nodes].cpu()]
        batch_input, batch_label, attn_mask = prepare_llm_batch(
            self.llm, self.num_views, self.num_tokens, feats, q_views, dist_views, 
            self.words, labels, node_names, self.label_names, self.tokenizer, is_eval
        )
        
        llm_device = self.llm.get_input_embeddings().weight.device
        batch_input = batch_input.to(llm_device)
        batch_label = batch_label.to(llm_device)
        attn_mask = attn_mask.to(llm_device)
        
        loss = 0
        preds = None
        
        if not is_eval:
            # Compute LLM loss
            llm_output = self.llm(
                labels=batch_label,
                attention_mask=attn_mask,
                return_dict=True,
                inputs_embeds=batch_input
            )
            llm_loss = llm_output.loss

            # Concatenate quantized embeddings from all views
            x = torch.concat([sum(q_views[i]) for i in range(self.num_views)], dim=1)
            
            # Feature reconstruction loss
            feat_loss = F.mse_loss(og_feats, self.feat_rec(x))
            
            # Label prediction loss with optional smoothing
            logits = self.label_rec(x)
            if self.label_smoothing > 0:
                num_classes = logits.size(-1)
                smooth_labels = torch.full_like(logits, self.label_smoothing / (num_classes - 1))
                smooth_labels.scatter_(1, labels.unsqueeze(1), 1.0 - self.label_smoothing)
                log_probs = logits.log_softmax(dim=1)
                label_loss = -(smooth_labels * log_probs).sum(dim=1).mean()
            else:
                preds = logits.log_softmax(dim=1)
                criterion = torch.nn.NLLLoss()
                label_loss = criterion(preds, labels)
            
            # Edge reconstruction loss
            edge_loss = torch.tensor(0.0, device=feats.device)
            if self.train_config.lamb_edge > 0:
                edge_loss = self._compute_edge_loss(feats, batch)
            
            # Combined loss
            loss = (self.train_config.lamb_llm * llm_loss + 
                   self.train_config.lamb_feat * feat_loss + 
                   self.train_config.lamb_label * label_loss +
                   self.train_config.lamb_edge * edge_loss)
            
            # Add commitment loss
            if self.train_config.beta_commit > 0:
                loss = loss + self.train_config.beta_commit * total_commit_loss
                
        else:
            # Generate predictions
            llm_output = self.llm.generate(
                max_new_tokens=20,
                attention_mask=attn_mask,
                inputs_embeds=batch_input
            )
            preds = self.tokenizer.batch_decode(llm_output[:, -20:])
            
        return Output(loss, preds, total_commit_loss)
    
    def _compute_edge_loss(self, node_embeddings, batch):
        """
        Compute adjacency reconstruction loss (Equation 10).
        
        Uses weighted binary cross entropy to handle imbalanced edge sampling.
        """
        block = batch.blocks[-1]
        src_nodes, dst_nodes = block.edges()
        num_pos_edges = src_nodes.shape[0]
        num_neg_samples = min(num_pos_edges, node_embeddings.shape[0] * 2)
        
        if num_neg_samples == 0:
            return torch.tensor(0.0, device=node_embeddings.device)
        
        # Positive edges
        src_feats_pos = node_embeddings[dst_nodes.long() % node_embeddings.shape[0]]
        dst_feats_pos = node_embeddings[src_nodes.long() % node_embeddings.shape[0]]
        edge_feats_pos = torch.cat([src_feats_pos, dst_feats_pos], dim=1)
        pos_preds = self.edge_predictor(edge_feats_pos).squeeze(-1)
        
        # Negative edges (random sampling)
        neg_src = torch.randint(0, node_embeddings.shape[0], (num_neg_samples,), device=node_embeddings.device)
        neg_dst = torch.randint(0, node_embeddings.shape[0], (num_neg_samples,), device=node_embeddings.device)
        src_feats_neg = node_embeddings[neg_src]
        dst_feats_neg = node_embeddings[neg_dst]
        edge_feats_neg = torch.cat([src_feats_neg, dst_feats_neg], dim=1)
        neg_preds = self.edge_predictor(edge_feats_neg).squeeze(-1)
        
        # Weighted BCE loss
        total_samples = num_pos_edges + num_neg_samples
        w_pos = total_samples / (2 * num_pos_edges + 1e-8)
        w_neg = total_samples / (2 * num_neg_samples + 1e-8)
        
        pos_loss = -w_pos * torch.log(pos_preds + 1e-8).mean()
        neg_loss = -w_neg * torch.log(1 - neg_preds + 1e-8).mean()
        
        return pos_loss + neg_loss
