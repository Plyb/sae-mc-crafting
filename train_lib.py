from collections import deque, defaultdict
from dataclasses import dataclass
from datetime import datetime
import gc
import itertools
import json
from typing import Any, Callable, Dict, Literal, List, Tuple

from datasets import Dataset, DatasetDict, load_dataset
from lightning import Fabric
from jaxtyping import Bool, Float, Int
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


RecipeBatch = Int[torch.Tensor, "b 3 3"]

def read_json(file_name):
    with open(file_name, 'r', encoding='utf-8') as f:
        return json.loads(next(f))

def reverse_dictionary(list):
    return {v: i for i, v in enumerate(list)}

class Tokenizer:
    def __init__(self):
        self.input_item_lookup = read_json('tokenizer/inputs.json')
        self.input_item_lookup.append('EMPTY')
        self.reverse_input_item_lookup = reverse_dictionary(self.input_item_lookup)

        self.result_item_lookup = read_json('tokenizer/results.json')
        self.reverse_result_item_lookup = reverse_dictionary(self.result_item_lookup)

    def num_input_items(self):
        return len(self.input_item_lookup)

    def num_result_items(self):
        return len(self.result_item_lookup)

    def encode_result_item(self, result_item):
        return self.reverse_result_item_lookup[result_item]

    def decode_result_items(self, result_token_ids: Int[torch.Tensor, "b"]) -> List[str]:
        return [self.result_item_lookup[id] for id in result_token_ids.tolist()]
    
    def decode_input_items(self, result_token_ids: Int[torch.Tensor, "b"]) -> List[str]:
        return [self.input_item_lookup[id] for id in result_token_ids.tolist()]

class Tags:
    def __init__(self, tokenizer: Tokenizer):
        self.tags = {k: set(v) for k, v in read_json('tokenizer/tags.json').items()}
        self.tags_to_ids = {k: i for i, k in enumerate(self.tags.keys())}
        self.ids_to_tags = list(self.tags.keys())
        self.item_ids_to_tag_ids = torch.zeros([tokenizer.num_result_items(), self.num_tags()]).bool()
        for tag, items in self.tags.items():
            tag_id = self.tags_to_ids[tag]
            for item in items:
                try:
                    item_id = tokenizer.encode_result_item(item)
                    self.item_ids_to_tag_ids[item_id, tag_id] = True
                except KeyError:
                    pass # not all items in the key dictionary are used as result items
        self.item_ids_to_tag_ids = self.item_ids_to_tag_ids.to('cuda')

        self.items_to_tags = defaultdict(list)
        for tag, items in self.tags.items():
            for item in items:
                self.items_to_tags[item].append(tag)

    def num_tags(self):
        return len(self.tags.keys())

    def get_tag_ids(self, items: Int[torch.Tensor, "b"]) -> Bool[torch.Tensor, "b num_tags"]:
        return self.item_ids_to_tag_ids[items]

@dataclass
class CraftingCNNConfig:
    embedding_dim: int
    hidden_dim: int
    n_layers_2by2: int
    n_layers_1by1: int

class CraftingCNN(nn.Module):
    def __init__(self, config, tokenizer, tags) -> None:
        super().__init__()

        self.config = config
        self.tags = tags
        self.tokenizer = tokenizer

        self.embedding = nn.Embedding(
            num_embeddings=tokenizer.num_input_items(),
            embedding_dim=config.embedding_dim
        )
        self.conv_3to2 = nn.Conv2d(config.embedding_dim, config.hidden_dim, kernel_size=2)
        self.mlp_2by2 = nn.Sequential(*[
            nn.Linear(config.hidden_dim, config.hidden_dim)
            for _ in range(config.n_layers_2by2)
        ])
        self.conv_2to1 = nn.Conv2d(config.hidden_dim, config.hidden_dim, kernel_size=2)
        self.mlp_1by1 = nn.Sequential(*[
            nn.Linear(config.hidden_dim, config.hidden_dim)
            for _ in range(config.n_layers_1by1)
        ])
        self.result_head = nn.Linear(config.hidden_dim, tokenizer.num_result_items())
        self.tags_head = nn.Linear(config.hidden_dim, tags.num_tags())

    def forward(self, input: RecipeBatch, labels: Int[torch.Tensor, "b"] | None = None):
        B = input.shape[0]

        x: Float[torch.Tensor, "b embedding_dim 3 3"] = self.embedding(input).transpose(1, 3)
        x: Float[torch.Tensor, "b 2 2 hidden_dim"] = self.conv_3to2(x).transpose(1, 3)
        x: Float[torch.Tensor, "b 2 2 hidden_dim"] = self.mlp_2by2(x).transpose(1, 3)
        x: Float[torch.Tensor, "b 1 1 hidden_dim"] = self.conv_2to1(x).transpose(1, 3)
        x: Float[torch.Tensor, "b hidden_dim"] = x.view(B, self.config.hidden_dim)
        x: Float[torch.Tensor, "b hidden_dim"] = self.mlp_1by1(x)

        results_logits: Float[torch.Tensor, "b num_result_items"] = self.result_head(x)
        tags_logits: Float[torch.Tensor, "b num_tags"] = self.tags_head(x)

        tags_probs: Float[torch.Tensor, "b num_tags"] = F.sigmoid(tags_logits)

        if labels is not None:
            tags_labels: Float[torch.Tensor, "b num_tags"] = self.tags.get_tag_ids(labels).float()

            loss_result: Float[torch.Tensor, ""] = F.cross_entropy(results_logits, labels).sum()
            loss_tags: Float[torch.Tensor, ""] = F.mse_loss(tags_probs, tags_labels)

            loss = loss_result + loss_tags
        else:
            loss = None

        return results_logits, tags_probs, loss

DatasetSize = Literal['tiny'] | Literal['small'] | Literal['medium'] | Literal['large']

def load_crafting_dataset(size: DatasetSize):
    ds: Dataset = load_dataset('json', data_files=f'/home/kobyjl/nobackup/autodelete/cs674/final/data/{size}.jsonl')['train'] # pyright: ignore
    
    train_prob = 0.9

    rng = np.random.default_rng(seed=42)

    random_bits = rng.random(len(ds)) < train_prob
    ds = ds.add_column('is_train', random_bits) # pyright: ignore

    train_ds = ds.filter(lambda row: row['is_train'])
    val_ds = ds.filter(lambda row: not row['is_train'])

    train_ds = train_ds.remove_columns(['is_train'])
    val_ds = val_ds.remove_columns(['is_train'])


    return DatasetDict({
        'train': train_ds,
        'validation': val_ds
    })

def parameter_count(model: CraftingCNN):
    return sum(p.numel() for p in model.parameters())

def top_predictions_results(tokenizer: Tokenizer, results_logits: Int[torch.Tensor, "num_result_ids"], top_k=5) -> Dict[str, float]:
    with torch.no_grad():
        result_probs = results_logits.softmax(dim=0)
        sorted_probs, indices = result_probs.sort(descending=True)
        sorted_probs, indices = sorted_probs[:top_k], indices[:top_k]

        names = tokenizer.decode_result_items(indices)
        return {name: prob for name, prob in zip(names, sorted_probs.tolist())}

def predicted_tags(tags: Tags, tags_probs: Float[torch.Tensor, "num_tags"], threshold=0.5) -> Dict[str, float]:
    return {tags.ids_to_tags[tag_id]: prob.item() for tag_id, prob in enumerate(tags_probs) if prob.item() > threshold}

def split_loss(split: str):
    def _split_loss(model: CraftingCNN, dataset: DatasetDict, batch_size: int):
        total_loss = 0
        dataloader = DataLoader(dataset[split], batch_size=batch_size) # pyright: ignore
        for batch in dataloader:
            _, _, batch_losses = model(batch['recipe'].to('cuda'), batch['result'].to('cuda'))
            total_loss += batch_losses.sum().item()
        return total_loss * batch_size / len(dataset[split])
    return _split_loss

train_loss = split_loss('train')
validation_loss = split_loss('validation')

def time_metric(_: CraftingCNN, _0: DatasetDict, _1: int):
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def result_accuracy(model: CraftingCNN, dataset: DatasetDict, batch_size: int):
    tokenizer = model.tokenizer

    dataloader = DataLoader(dataset['validation'], batch_size=batch_size) # pyright: ignore

    correct_predictions = 0
    for batch in dataloader:
        result_logits_batch, _, _ = model(batch['recipe'].to('cuda'), batch['result'].to('cuda'))

        predictions = [next(iter(top_predictions_results(tokenizer, result_logits, top_k=1).keys())) for result_logits in result_logits_batch]
        labels = tokenizer.decode_result_items(batch['result'])
        correct_predictions = sum(1 for prediction, label in zip(predictions, labels) if prediction == label)

    return correct_predictions / len(dataset['validation'])

def tags_accuracy(model: CraftingCNN, dataset: DatasetDict, batch_size: int):
    tags = model.tags

    dataloader = DataLoader(dataset['validation'], batch_size=batch_size) # pyright: ignore
    
    total_tag_inaccuracy = 0
    for batch in dataloader:
        tags_labels = tags.get_tag_ids(batch['result']).float()
        _, tags_probs, _ = model(batch['recipe'].to('cuda'), batch['result'].to('cuda'))

        total_tag_inaccuracy += (tags_labels - tags_probs).abs().sum().item()

    return total_tag_inaccuracy / (len(dataset['validation']) * tags.num_tags())

def is_batch_size_functional(fabric: Fabric, model: CraftingCNN, dataset: DatasetDict, batch_size: int):
    batch = dataset['train'][:batch_size]
    try:
        _, _, loss = model(batch['recipe'].to('cuda'), batch['result'].to('cuda'))
        fabric.backward(loss)
        return True
    except torch.OutOfMemoryError:
        return False

def find_optimal_batch_size(fabric: Fabric, model: CraftingCNN, dataset: DatasetDict, optimizer: optim.Optimizer, run_id: str):
    init_ckpt_path = f'/home/kobyjl/nobackup/autodelete/cs674/final/runs/{run_id}/checkpoints/init.ckpt'
    fabric.save(init_ckpt_path, { 'model': model, 'optimizer': optimizer })

    batch_size = 1
    dataset_size = len(dataset['train'])
    max_batch_size = min(dataset_size, 64)
    while batch_size < max_batch_size:
        if is_batch_size_functional(fabric, model, dataset, batch_size * 2):
            batch_size *= 2
        else:
            batch_size //= 2 # give some breathing room
            break

    gc.collect()
    torch.cuda.empty_cache()

    fabric.load(init_ckpt_path, { 'model': model, 'optimizer': optimizer })

    gc.collect()
    torch.cuda.empty_cache()

    return batch_size

@dataclass
class Hyperparameters:
    lr: float = 0.001
    betas: Tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.01

def flush_print(*args):
    print(*args, flush=True)

def train(
        model: CraftingCNN,
        dataset: DatasetDict,
        metrics: Dict[str, Callable[[CraftingCNN, DatasetDict, int], Any]],
        max_batches: float = float('inf'),
        hyperparameters: Hyperparameters = Hyperparameters(),
        log = flush_print
):
    run_id = datetime.now().strftime('%Y-%m-%d-%H-%M-%S.%f')
    log(f'training run: {run_id}')

    checkpoint_folder = f'/home/kobyjl/nobackup/autodelete/cs674/final/runs/{run_id}/checkpoints'

    fabric = Fabric()

    model, optimizer = fabric.setup(model, optim.AdamW(model.parameters(), hyperparameters.lr, hyperparameters.betas, weight_decay=hyperparameters.weight_decay))

    batch_size = find_optimal_batch_size(fabric, model, dataset, optimizer, run_id)
    log(f'training with batch size {batch_size}')

    dataloader = DataLoader(dataset['train'], shuffle=True, batch_size=batch_size) # pyright: ignore
    dataloader = fabric.setup_dataloaders(dataloader)

    log('init', {name: metric(model, dataset, batch_size) for name, metric in metrics.items()})

    last_val_losses = deque([float('inf')], maxlen=10)
    best_val_loss_so_far = float('inf')


    batches_seen = 0
    for epoch in range(100):
        for batch in dataloader:
            optimizer.zero_grad()
            _, _, loss = model(batch['recipe'].to('cuda'), batch['result'].to('cuda')) # pyright: ignore
            fabric.backward(loss)
            optimizer.step()

            batches_seen += 1
        torch.cuda.empty_cache()
        log(epoch, {name: metric(model, dataset, batch_size) for name, metric in metrics.items()})
        val_loss = train_loss(model, dataset, batch_size) # should this be just a portion of the train data?
        old_val_loss = last_val_losses[0]
        last_val_losses.append(val_loss)
        if all(map(lambda other: old_val_loss < other, last_val_losses)):
            log('breaking early')
            break

        if val_loss < best_val_loss_so_far:
            best_val_loss_so_far = val_loss
            fabric.save(f'{checkpoint_folder}/best.ckpt', { 'model': model, 'optimizer': optimizer })


        if batches_seen >= max_batches:
            log('hit max batches')
            break

    fabric.load(f'{checkpoint_folder}/best.ckpt', { 'model': model, 'optimizer': optimizer })

    return batch_size

def parameter_sweep(dataset: DatasetDict, tokenizer: Tokenizer, tags: Tags, configs: List[CraftingCNNConfig], parameter_options: Dict[str, List[Any]]):
    train_parameter_tuples = [[(k, option) for option in options] for k, options in parameter_options.items()]
    train_parameter_combos = [Hyperparameters(**{ k: option for k, option in combo }) for combo in itertools.product(*train_parameter_tuples)]

    parameter_combos = itertools.product(configs, train_parameter_combos)
    best_combo = None
    best_combo_score = float('-inf')
    for cnn_config, train_parameters in parameter_combos:
        cnn = CraftingCNN(cnn_config, tokenizer, tags)
        batch_size = train(cnn, dataset, metrics={}, max_batches=1000, hyperparameters=train_parameters, log=(lambda *args: None))
        capped_dataset = DatasetDict({ 'train': dataset['train'].select(range(min(5_000, len(dataset['train'])))) })
        score = -train_loss(cnn, capped_dataset, batch_size)

        print(cnn_config, train_parameters, score, flush=True)
        if best_combo_score is None or score > best_combo_score:
            best_combo_score = score
            best_combo = (cnn_config, train_parameters)
    return best_combo, best_combo_score


