```python
from train_lib import load_crafting_dataset, Tokenizer, Tags, CraftingCNNConfig, parameter_sweep, CraftingCNN, parameter_count, top_predictions_results, predicted_tags, train, train_loss, validation_loss, result_accuracy, tags_accuracy
```

```python
dataset = load_crafting_dataset('tiny').with_format('torch')
```

```python
tokenizer = Tokenizer()
tags = Tags(tokenizer)
config = CraftingCNNConfig(
    embedding_dim=16,
    hidden_dim=16,
    n_layers_2by2=4,
    n_layers_1by1=4,
)
```

```python
(config, hyperparameters), _ = parameter_sweep(dataset, tokenizer, tags, [config], {'lr': [0.01, 0.02]})
```

```python
cnn = CraftingCNN(config, tokenizer, tags).to('cuda')
parameter_count(cnn)
```

```python
input = dataset['train'][0]['recipe'].view(1, 3, 3).to('cuda')
label = dataset['train'][0]['result'].view(1).to('cuda')
result_logits, tag_probs, loss = cnn(input, label)
tokenizer.decode_result_items(label)
```

```python
top_predictions_results(tokenizer, result_logits.squeeze(0))
```

```python
predicted_tags(tags, tag_probs.squeeze(0), threshold=0.6)
```

```python
train(cnn, dataset, {'train loss': train_loss, 'val loss': validation_loss, 'result accuracy': result_accuracy, 'tags': tags_accuracy}, hyperparameters=hyperparameters)
```

```python
train_loss(cnn, dataset, 64)
```

```python
result_logits, tags_probs, _ = cnn(input)
print(top_predictions_results(tokenizer, result_logits.squeeze()))
print(predicted_tags(tags, tags_probs.squeeze(0), threshold=0.1))
```

