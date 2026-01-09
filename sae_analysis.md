```python
"""
Stack:
- Get tops and bottoms
- measure activation on a given input
- load input and sae model
"""
```

| layer | training run | final accuracy |
| --------------- | --------------- | --------------- |
| mlp_2by2[[0]] | 2025-12-03-11-43-07.065467 | 0.16807 |
| mlp_2by2[[1]] | 2025-12-03-11-42-39.101328 | 0.15966 |
| mlp_1by1[[0]] | 2025-12-03-11-42-45.572453 | 0.06723 |
| mlp_1by1[[1]] | 2025-12-03-11-42-53.165394 | 0.12605 |


```python
from lightning import Fabric
from train_lib import Tokenizer, Tags, CraftingCNN, CraftingCNNConfig, load_crafting_dataset, top_predictions_results
from sae_lib import CNNWithSAE, CaptureOutput, access, set_access

def insert_capture_at_sae(model):
    encoder = model.sae.encoder
    captured_encoder = CaptureOutput(encoder)
    model.sae.encoder = captured_encoder
    return model, captured_encoder


def load_cnn_with_captured_sae(run_id: str, layer: str):
    path = f'/home/kobyjl/nobackup/autodelete/cs674/final/runs/{run_id}/checkpoints/best.ckpt'
    tokenizer = Tokenizer()
    tags = Tags(tokenizer)

    config = CraftingCNNConfig(
        embedding_dim=8,
        hidden_dim=20,
        n_layers_2by2=2,
        n_layers_1by1=2,
    )

    cnn = CraftingCNN(config, tokenizer, tags).to('cuda')
    cnn_with_sae = CNNWithSAE(cnn, layer, expanded_dim=320, sparsity_target=0.05, sparsity_lambda=1e-4)
    fabric = Fabric()

    fabric.load(path, { 'model': cnn_with_sae })

    cnn_with_sae, captured_encoder = insert_capture_at_sae(cnn_with_sae)

    return cnn_with_sae, captured_encoder

def load_cnn_with_sae_0():
    return load_cnn_with_captured_sae('2025-12-03-11-43-07.065467', 'mlp_2by2[0]')
def load_cnn_with_sae_1():
    return load_cnn_with_captured_sae('2025-12-03-11-42-39.101328', 'mlp_2by2[1]')
def load_cnn_with_sae_2():
    return load_cnn_with_captured_sae('2025-12-03-11-42-45.572453', 'mlp_1by1[0]')
def load_cnn_with_sae_3():
    return load_cnn_with_captured_sae('2025-12-03-11-42-53.165394', 'mlp_1by1[1]')
```

```python
cs0, cap0 = load_cnn_with_sae_0()
cs1, cap1 = load_cnn_with_sae_1()
cs2, cap2 = load_cnn_with_sae_2()
cs3, cap3 = load_cnn_with_sae_3()
```

```python
print(cs0)
```

```python
print(cap0)
```

```python
from train_lib import load_crafting_dataset
tiny_dataset = load_crafting_dataset('tiny').with_format('torch')
```

```python
cs0(tiny_dataset['train']['recipe'][:].to('cuda'))
print(cap0.outputs.shape)
```

```python
import torch
from dataclasses import dataclass

@dataclass
class InputIdentifier:
    training_example: torch.Tensor
    coord: torch.Tensor
    softmax_activation: torch.Tensor

@dataclass
class FeatureInfo:
    max_input: InputIdentifier
    min_input: InputIdentifier

def get_max_input_identifer(activations, top_k):
    num_features = activations.shape[-1]
    other_dims = torch.tensor(activations.shape[1:-1], dtype=torch.int)
    other_dim_modulos = other_dims.flip(dims=(0,)).cumprod(dim=0).flip(dims=(0,)).to('cuda').view(-1, 1, 1)
    flattened_activations = activations.view(-1, num_features)
    
    max_indices = flattened_activations.topk(k=top_k, dim=0, sorted=True).indices
    max_training_example = max_indices // other_dims.prod()
    max_coord = max_indices % other_dim_modulos // (other_dim_modulos / other_dim_modulos[-1]) if len(other_dims) > 0 else torch.tensor([], dtype=torch.int)
    max_training_example = max_training_example.transpose(-1, -2)
    max_coord = max_coord.transpose(-1, -2) if len(max_coord) else torch.tensor([], dtype=torch.int)

    #softmax_activations = flattened_activations.softmax(dim=0).T.gather(dim=1, index=max_indices).T
    #print((flattened_activations.softmax(dim=0).topk(k=top_k, dim=0).indices[0] == max_indices[0]))
    softmax_activations = flattened_activations.topk(k=top_k, dim=0, sorted=True).values

    return InputIdentifier(
        training_example=max_training_example,
        coord=max_coord,
        softmax_activation=softmax_activations,
    )


def get_feature_information(cs, dataset, top_k=5):
    cap = cs.sae.encoder
    cs(dataset['train']['recipe'][:].to('cuda'))

    max_input = get_max_input_identifer(cap.outputs, top_k)
    min_input = get_max_input_identifer(-cap.outputs, top_k)

    return FeatureInfo(
        max_input=max_input,
        min_input=min_input,
    )
```

```python
fi0 = get_feature_information(cs0, tiny_dataset, top_k=10)
fi1 = get_feature_information(cs1, tiny_dataset, top_k=10)
fi2 = get_feature_information(cs2, tiny_dataset, top_k=10)
fi3 = get_feature_information(cs3, tiny_dataset, top_k=10)
```

```python
fi1.max_input.softmax_activation[:, 0]
```

```python
from train_lib import Tokenizer
import string

def get_used_recipe(recipe_index, dataset):
    return dataset['train']['recipe'][recipe_index]

def get_short_label(name, previous_short_labels):
    if name == 'EMPTY':
        return '.'
    name = name[10:] # chop off 'minecraft:' prefix

    for c in name:
        if not any(c == psl for psl in previous_short_labels):
            return c
    for c in string.ascii_lowercase:
       if not any(c == psl for psl in previous_short_labels):
            return c
    return '!'


def get_short_labels(used_inputs, tokenizer: Tokenizer):
    names = tokenizer.decode_input_items(used_inputs)
    short_labels = []
    for name in names:
        short_labels.append(get_short_label(name, short_labels))
    ids_to_short_labels = {id: label for id, label in zip(used_inputs.tolist(), short_labels)}
    short_labels_to_names = {label: name for label, name in zip(short_labels, names)}
    return ids_to_short_labels, short_labels_to_names

def get_used_inputs(recipe):
    item_ids = recipe.flatten().unique()
    return item_ids

def get_pretty_recipe(recipe_index, coord, dataset, tokenizer: Tokenizer):
    recipe = get_used_recipe(recipe_index, dataset)
    used_inputs = get_used_inputs(recipe)
    ids_to_short_labels, short_labels_to_names = get_short_labels(used_inputs, tokenizer)
    label_grid = [
        [ids_to_short_labels[id] for id in row] for row in recipe.tolist()
    ]
    key = '\n'.join([f'{k}: {v.replace('minecraft:', '')}' for k, v in short_labels_to_names.items()])

    if len(coord) == 2:
        coord = coord.int().tolist()
        for x in range(coord[0], coord[0] + 2):
            for y in range(coord[1], coord[1] + 2):
                label_grid[x][y] = label_grid[x][y].upper()

    return '\n'.join([''.join(row) for row in label_grid]), key

pretty_recipe, short_labels_to_names = get_pretty_recipe(0, torch.tensor([1, 0]), tiny_dataset, Tokenizer())
print(pretty_recipe)
print(short_labels_to_names)

```

```python
def transpose(l):
    # short circuits at shortest nested list if table is jagged:
    return list(map(list, zip(*l)))
```

```python
from tabulate import tabulate

def get_pretty_multi_recipe(recipe_indices, coords, softmax_activations, dataset, tokenizer: Tokenizer):
    outputs = tokenizer.decode_result_items(dataset['train']['result'][recipe_indices])
    cells = [[tabulate([get_pretty_recipe(index, coord, dataset, tokenizer)], tablefmt='plain'), f'{sa:.5f}', output] for index, coord, sa, output in zip(recipe_indices.tolist(), coords, softmax_activations, outputs)]
    return tabulate(transpose(cells), tablefmt='plain')
print(get_pretty_multi_recipe(torch.tensor([1, 2, 3]), [[], [], []], [0.01, 0.02, 0.03], tiny_dataset, Tokenizer()))
```

```python
def get_pretty_input_identifier_row(ii: InputIdentifier, feature_index, dataset, tokenizer: Tokenizer):
    recipe_indices = ii.training_example[feature_index]
    if len(ii.coord) > 0:
        coords = torch.stack([dim[feature_index] for dim in ii.coord]).T
    else:
        coords = [[]] * ii.training_example.shape[-1]
    softmax_activations = ii.softmax_activation[:, feature_index]
    return get_pretty_multi_recipe(recipe_indices, coords, softmax_activations, dataset, tokenizer)

print(get_pretty_input_identifier_row(fi1.max_input, 0, tiny_dataset, Tokenizer()))
```

```python
def get_pretty_feature_info(fi: FeatureInfo, feature_index, dataset, tokenizer: Tokenizer):
    return tabulate([
        ['top', get_pretty_input_identifier_row(fi.max_input, feature_index, dataset, tokenizer)],
        ['---', '---'],
        ['bottom', get_pretty_input_identifier_row(fi.min_input, feature_index, dataset, tokenizer)]
    ])
print(get_pretty_feature_info(fi3, 0, tiny_dataset, Tokenizer()))
```

```python
tokenizer = Tokenizer()
features = iter(range(320))
feature_visualizations = map(lambda i: get_pretty_feature_info(fi3, i, tiny_dataset, tokenizer), range(320))
```

```python
def not_locked(fi):
    for i in range(320):
       if not fi.max_input.softmax_activation[:, i].allclose(torch.tensor(1.0), 1e-4) and not fi.min_input.softmax_activation[:, i].allclose(torch.tensor(0.0), 1e-4):
            yield i
nl = not_locked(fi1)
```

```python
def print_next(i):
    print(i)
    print(get_pretty_feature_info(fi1, i, tiny_dataset, tokenizer))
```

```python
print_next(next(nl))
```

#### 1
| Id | Label |
| ----- | ------ | 
| 65 | 2x2 polished diorite |
| 66 | empty left? |
| 73 | empty right? |
| 74 | magenta wool in the top right |
| 76 | warped stem on the right, empty on left |
| 2 | 2x2 Brown wool |
| 6 | empty left, stripped birch logs right |
| 17 | 2x2 orange_wool |
| 18 | empty left? |
| 19 | 2x2 warped_stem |
| 24 | 2x2 Cyan wool |
| 25 | 2x2 brown wool |
| 26 | 2x2 warped_stem (secondarily warped stem on right) |
| 29 | red sand on right |
| 37 | 2x2 lime wool |
| 38 | non-empty right? |
| 41 | 2x2 polished granite |
| 44 | empty top right |
| 45 | 2x2 light gray wool |
| 46 | 2x2 warped stem (very small warped stem on right) |
| 51 | empty bottom right? |
| 52 | 2x2 spruce logs/spruce logs on the right | 
| 56 | Crimson planks on left, sticks on right |
| 57 | 2x2 orange wool |
| 58 | top right of a soul lantern |
| 59 | 2x2 polished granite |
| 60 | empty left? |
| 63 | 2x2 warped stem |


#### 0
| Id | Label    |
|--------------- | --------------- |
| 6 | green wool or copper block 2x2 |
| 11 | 2 empty slots on the right |
| 12 | no empty slots |
| 13 | 2x2 blue wool |
| 18 | 2x2 stripped cherry log |
| 19 | no empty slots on the left? |
| 21 | empty slots on left, with stripped log on right|
| 23 | comparator bottom left |
| 25 | warped stem on the right |
| 28 | 2x2 clay balls |
| 38 | empty upper right? |
| 40 | 2x2 brown wool |


```python
import torch
import torch.nn as nn
from typing import Dict


class ElementwiseMultiply(nn.Module):
    """
    A module that performs elementwise multiplication with a learned vector.
    
    The vector is initialized to ones, except at specified indices which are
    set to custom values provided in the constructor.
    
    Args:
        length: Length of the multiplication vector
        custom_values: Dictionary mapping indices to custom initial values
    """
    
    def __init__(self, length: int, custom_values: Dict[int, float]):
        super().__init__()
        
        # Initialize vector of ones
        vector = torch.ones(length)
        
        # Set custom values at specified indices
        for idx, value in custom_values.items():
            if 0 <= idx < length:
                vector[idx] = value
            else:
                raise ValueError(f"Index {idx} is out of bounds for length {length}")
        
        # Register as a parameter so it can be learned during training
        self.vector = nn.Parameter(vector)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs elementwise multiplication of input with the vector.
        
        Args:
            x: Input tensor of shape (..., length)
            
        Returns:
            Output tensor of same shape as input
        """
        return x * self.vector
```

```python
def insert_sae_intervention(cs: CNNWithSAE, custom_elements: Dict[int, float]):
    ewm = ElementwiseMultiply(320, custom_elements).to('cuda')

    cs.sae.encoder.inner = nn.Sequential(
        cs.sae.encoder.inner[0],
        cs.sae.encoder.inner[1],
        ewm,
    )
    return cs
```

```python
cs1, cap1 = load_cnn_with_sae_0()
```

```python
from train_lib import top_predictions_results
b = tokenizer.reverse_input_item_lookup['minecraft:brown_wool']
s = tokenizer.reverse_input_item_lookup['minecraft:stick']
e = 295
brown_banner_recipe = torch.tensor([[
    [b, b, b],
    [b, b, b],
    [e, s, e]
]]).to('cuda')
print(top_predictions_results(tokenizer, cs1(brown_banner_recipe)[0][0]))
print(cap1.outputs[:, :, :, 40])
print(cap1.outputs[:, :, :, 13])
```

```python
cs1 = insert_sae_intervention(cs1, { 40: 0, 13: 300 })
```

```python
print(top_predictions_results(tokenizer, cs1(brown_banner_recipe)[0][0]))
print(cap1.outputs[:, :, :, 40])
print(cap1.outputs[:, :, :, 13])
```

```python
cs1.sae.encoder.outputs
```



