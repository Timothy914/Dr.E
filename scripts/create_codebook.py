"""
Codebook generation script for Dr.E framework.

This script creates a codebook from LLM token embeddings, filtered to include
only meaningful English words. The codebook is used by the Vector Quantization
module to align GNN embeddings with the LLM token space.

Usage:
    python scripts/create_codebook.py --llm_path /path/to/Llama-2-7b-hf
"""

import os
import argparse
import re
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


def is_meaningful_word(word):
    """
    Check if a word is meaningful for the codebook.
    
    Filters out:
    - Non-alphabetic tokens
    - Too short/long words
    - Words starting with special characters
    
    Args:
        word: Token string to check
        
    Returns:
        True if word should be included in codebook
    """
    # Must be alphabetic
    if not word.isalpha():
        return False
    
    # Length constraints
    if len(word) < 3 or len(word) > 15:
        return False
    
    # Must be lowercase (avoid proper nouns)
    if not word.islower():
        return False
    
    return True


def main(llm_path, output_dir, min_words=2000):
    """
    Generate codebook from LLM token embeddings.
    
    Args:
        llm_path: Path to LLM model
        output_dir: Directory to save codebook files
        min_words: Minimum number of words to include
    """
    print(f"Loading tokenizer from {llm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_path, local_files_only=True)
    
    print(f"Loading model embeddings from {llm_path}...")
    model = AutoModel.from_pretrained(
        llm_path, 
        torch_dtype=torch.float16,
        device_map="auto",
        local_files_only=True
    )
    
    # Get embedding layer
    embeddings = model.get_input_embeddings()
    vocab_size = embeddings.weight.shape[0]
    embed_dim = embeddings.weight.shape[1]
    print(f"Vocabulary size: {vocab_size}, Embedding dim: {embed_dim}")
    
    # Filter meaningful words
    print("Filtering meaningful words...")
    words = []
    word_ids = []
    
    for token_id in tqdm(range(vocab_size)):
        token = tokenizer.decode([token_id])
        # Remove special characters that Llama adds
        clean_token = token.replace('▁', '').strip()
        
        if is_meaningful_word(clean_token):
            words.append(clean_token)
            word_ids.append(token_id)
    
    print(f"Found {len(words)} meaningful words")
    
    if len(words) < min_words:
        print(f"Warning: Only found {len(words)} words, less than minimum {min_words}")
    
    # Extract embeddings for selected words
    print("Extracting embeddings...")
    word_ids_tensor = torch.tensor(word_ids)
    word_embeddings = embeddings.weight[word_ids_tensor].detach().float()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save words
    words_path = os.path.join(output_dir, "words.txt")
    with open(words_path, 'w', encoding='utf-8') as f:
        for word in words:
            f.write(word + '\n')
    print(f"Saved {len(words)} words to {words_path}")
    
    # Save embeddings
    embs_path = os.path.join(output_dir, "word_embs.pt")
    torch.save(word_embeddings, embs_path)
    print(f"Saved embeddings {word_embeddings.shape} to {embs_path}")
    
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate codebook from LLM")
    parser.add_argument("--llm_path", type=str, required=True,
                        help="Path to LLM model")
    parser.add_argument("--output_dir", type=str, default="ckpts/codebook",
                        help="Output directory for codebook files")
    parser.add_argument("--min_words", type=int, default=2000,
                        help="Minimum number of words")
    
    args = parser.parse_args()
    main(args.llm_path, args.output_dir, args.min_words)
