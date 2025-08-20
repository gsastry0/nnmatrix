#!/usr/bin/env python3
"""
Extract neural network weights for cmatrix visualization.
Supports any model available on Hugging Face.
"""

import sys
import argparse
import os

def extract_weights(model_name, max_weights=50000, layer_filter=None):
    """Extract weights from a Hugging Face model and stream to stdout."""
    try:
        from transformers import AutoModel, AutoConfig
        import torch
        
        # Print status to stderr so it doesn't interfere with weight stream
        print(f"Loading model {model_name}...", file=sys.stderr)
        
        # Load model
        model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        
        print(f"Extracting weights...", file=sys.stderr)
        
        # Print header comment
        print(f"# Weights from {model_name}")
        if layer_filter:
            print(f"# Layer filter: {layer_filter}")
        print(f"# Max weights: {max_weights}")
        
        weight_count = 0
        
        # Extract weights from all parameters
        for name, param in model.named_parameters():
            # Apply layer filter if specified
            if layer_filter:
                if layer_filter == 'attention' and 'attn' not in name:
                    continue
                elif layer_filter == 'feedforward' and 'mlp' not in name and 'fc' not in name:
                    continue
                elif layer_filter == 'embedding' and 'embed' not in name:
                    continue
            
            # Only process weight tensors (skip biases)
            if 'weight' in name and param.dim() >= 1:
                weights = param.flatten().detach().cpu().numpy()
                
                for weight in weights:
                    if weight_count >= max_weights:
                        print(f"Reached max weights limit ({max_weights})", file=sys.stderr)
                        return
                    
                    print(f"{weight:.6f}")
                    weight_count += 1
                    
                    # Flush output periodically for streaming
                    if weight_count % 1000 == 0:
                        sys.stdout.flush()
                        print(f"Extracted {weight_count} weights...", file=sys.stderr)
        
        print(f"Extraction complete: {weight_count} weights", file=sys.stderr)
        
    except ImportError:
        print("Error: transformers and torch libraries required", file=sys.stderr)
        print("Install with: pip install transformers torch", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading model {model_name}: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Extract neural network weights for cmatrix')
    parser.add_argument('model', help='Model name (e.g., gpt2, bert-base-uncased)')
    parser.add_argument('--max-weights', type=int, default=50000, 
                       help='Maximum number of weights to extract (default: 50000)')
    parser.add_argument('--layers', choices=['attention', 'feedforward', 'embedding'], 
                       help='Filter by layer type')
    
    args = parser.parse_args()
    
    extract_weights(args.model, args.max_weights, args.layers)

if __name__ == '__main__':
    main()