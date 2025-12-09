from lightning import Fabric

from train_lib import CraftingCNN, CraftingCNNConfig, Tags, Tokenizer

def load_pretrained_cnn(run_id: str, config: CraftingCNNConfig):
    path = f'/home/kobyjl/nobackup/autodelete/cs674/final/runs/{run_id}/checkpoints/best.ckpt'
    tokenizer = Tokenizer()
    tags = Tags(tokenizer)
    cnn = CraftingCNN(config, tokenizer, tags).to('cuda')
    fabric = Fabric()

    fabric.load(path, { 'model': cnn })

    return cnn

def load_tiny():
    config = CraftingCNNConfig(
        embedding_dim=8,
        hidden_dim=20,
        n_layers_2by2=2,
        n_layers_1by1=2,
    )
    run_id = '2025-11-26-11-18-02'
    return load_pretrained_cnn(run_id, config)

def load_small():
    config = CraftingCNNConfig(
        embedding_dim=64,
        hidden_dim=128,
        n_layers_2by2=24,
        n_layers_1by1=32,
    )
    run_id = '2025-11-26-12-30-35.431228'
    return load_pretrained_cnn(run_id, config)

import torch
from train_lib import top_predictions_results
from typing import List

def predict_output(model: CraftingCNN, recipe: List[List[int]], tokenizer: Tokenizer):
    results_logits, _, _ = model(torch.tensor([recipe]).to('cuda'))
    return top_predictions_results(tokenizer, results_logits[0])
