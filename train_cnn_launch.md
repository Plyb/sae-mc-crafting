```python
from typing import Any, Dict, List

from datasets import DatasetDict

from train_lib import CraftingCNN, CraftingCNNConfig, DatasetSize, load_crafting_dataset, parameter_count, parameter_sweep, result_accuracy, Tags, tags_accuracy, time_metric, train, train_loss, Tokenizer, validation_loss
```

```python
def do_training_run(
        dataset: DatasetDict, 
        tokenizer: Tokenizer,
        tags: Tags,
        configs: List[CraftingCNNConfig],
        hyperparameter_options: Dict[str, List[Any]]
):
    (config, hyperparameters), _ = parameter_sweep(dataset, tokenizer, tags, configs, hyperparameter_options)
    cnn = CraftingCNN(config, tokenizer, tags).to('cuda')
    print(f'parameter count {parameter_count(cnn)}')
    train(
        cnn,
        dataset,
        {
            'train loss': train_loss,
            'val loss': validation_loss,
            'result accuracy': result_accuracy,
            'tags': tags_accuracy,
            'time': time_metric,
        },
        hyperparameters=hyperparameters
    )
    

def main(size: DatasetSize):
    print(size)
    tokenizer = Tokenizer()
    tags = Tags(tokenizer)

    hyperparameter_options = {
        'lr': [0.01, 0.001, 0.0001],
        'betas': [(0.8, 0.99), (0.9, 0.999), (0.99, 0.9999)],
        'weight_decay': [0.1, 0.01, 0.001]
    }

    dataset = load_crafting_dataset(size).with_format('torch')

    if size == 'tiny':
        configs = [
            CraftingCNNConfig(
                embedding_dim=16,
                hidden_dim=16,
                n_layers_2by2=4,
                n_layers_1by1=4
            ),
            CraftingCNNConfig(
                embedding_dim=32,
                hidden_dim=12,
                n_layers_2by2=2,
                n_layers_1by1=2,
            ),
            CraftingCNNConfig(
                embedding_dim=8,
                hidden_dim=20,
                n_layers_2by2=2,
                n_layers_1by1=2,
            ),
            CraftingCNNConfig(
                embedding_dim=16,
                hidden_dim=12,
                n_layers_2by2=18,
                n_layers_1by1=18,
            )
        ]
    elif size == 'small':
        configs = [
            CraftingCNNConfig(
                embedding_dim=128,
                hidden_dim=96,
                n_layers_2by2=48,
                n_layers_1by1=48,
            ),
            CraftingCNNConfig(
                embedding_dim=512,
                hidden_dim=96,
                n_layers_2by2=32,
                n_layers_1by1=32,
            ),
            CraftingCNNConfig(
                embedding_dim=64,
                hidden_dim=128,
                n_layers_2by2=24,
                n_layers_1by1=32,
            ),
            CraftingCNNConfig(
                embedding_dim=96,
                hidden_dim=64,
                n_layers_2by2=128,
                n_layers_1by1=128,
            ),
        ]
    elif size == 'medium' or size == 'large':
        configs = [
            CraftingCNNConfig(
                embedding_dim=256,
                hidden_dim=192,
                n_layers_2by2=128,
                n_layers_1by1=128,
            ),
            CraftingCNNConfig(
                embedding_dim=768,
                hidden_dim=192,
                n_layers_2by2=128,
                n_layers_1by1=128,
            ),
            CraftingCNNConfig(
                embedding_dim=128,
                hidden_dim=256,
                n_layers_2by2=96,
                n_layers_1by1=64,
            )
        ]
    else:
        raise Exception(f'unrecognized size: {size}')
    do_training_run(dataset, tokenizer, tags, configs, hyperparameter_options)


```

```python
import sys

if __name__ == '__main__':
    size = sys.argv[1]
    main(size)
```

```python
def size_check():
    tokenizer = Tokenizer()
    tags = Tags(tokenizer)

    config = CraftingCNNConfig(
        embedding_dim=128,
        hidden_dim=128,
        n_layers_2by2=128,
        n_layers_1by1=128,
    )
    cnn = CraftingCNN(config, tokenizer, tags).to('cuda')
    return parameter_count(cnn)
```

