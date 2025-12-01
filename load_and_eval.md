| Dataset Size | Parameters | Result Accuracy | Tag Accuracy | Embedding dim | Hidden dim | 2 by 2 Layers | 1 by 1 Layers | Learning Rate | Betas | Weight decay | Run id |
| --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- | --------------- |
| tiny | 20,440 | 0.277 | 0.00989 | 8 | 20 | 2 | 2 | 0.01 | (0.8, 0.99) | 0.001 | 2025-11-26-11-18-02 | 
| small | 1,128,864 | 0.0038 | 0.00435 | 64 | 128 | 24 | 32 | 0.0001 | (0.8, 0.99) | 0.001 | 2025-11-26-12-30-35.431228 |


```python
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
```

```python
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
```

```python
tokenizer = Tokenizer()
a = tokenizer.reverse_input_item_lookup['minecraft:acacia_planks']
e = tokenizer.reverse_input_item_lookup['EMPTY']
```

```python
import torch

tiny = load_tiny()
small = load_small()
```

```python
from train_lib import top_predictions_results
from typing import List

def predict_output(model: CraftingCNN, recipe: List[List[int]], tokenizer: Tokenizer):
    results_logits, _, _ = model(torch.tensor([recipe]).to('cuda'))
    return top_predictions_results(tokenizer, results_logits[0])
```

```python
predict_output(tiny, [[e, e, e], [a, e, a], [a, a, a]], tokenizer)
```

```python
i = tokenizer.reverse_input_item_lookup['minecraft:iron_ingot']
s = tokenizer.reverse_input_item_lookup['minecraft:stick']
predict_output(small, [[i, i, i], [e, s, e], [e, s, e]], tokenizer)
```

