```python
import json
from pathlib import Path

_print = print
print = lambda *args: _print(*args, flush=True)
print('python loaded')

RECIPES_DIR = Path("data/recipes")
shaped_recipes = []

for json_path in RECIPES_DIR.glob("*.json"):
    with open(json_path, "r") as f:
        data = json.load(f)
        if data.get("type") == "minecraft:crafting_shaped":
            shaped_recipes.append(data)

print(f"Found {len(shaped_recipes)} shaped recipes")
```

```python
import itertools
item_objects = list(itertools.chain.from_iterable([r['key'].values() for r in shaped_recipes]))
print(item_objects)
```

```python
import json
from pathlib import Path

TAGS_DIR = Path("data/tags/items")

tags_dict = {f"minecraft:{json_path.stem}": json.load(open(json_path))['values'] for json_path in TAGS_DIR.glob("*.json")}

print(tags_dict)
```

```python
tags_dict = { k: set(tags_dict[k]) for k in tags_dict }
```

```python
def transitive_step_tags_dict(tags_dict):
    changed = False
    updated = {}
    for k, values in tags_dict.items():
        updated_values = set(values)
        for value in values:
            if value[0] == '#':
                transitive_values = tags_dict[value[1:]]
                updated_values.update(transitive_values)
                updated_values.remove(value)
                changed = True
        updated[k] = updated_values

    return changed, updated
```

```python
changed = True
while changed:
    print('step')
    changed, tags_dict = transitive_step_tags_dict(tags_dict)
```


```python
with open('tokenizer/tags.json', 'w', encoding='utf-8') as f:
    f.write(json.dumps({k: list(v) for k, v in tags_dict.items()}))
```

```python
def items_from_item_object(item_object):
    if isinstance(item_object, list):
        return set(itertools.chain.from_iterable([items_from_item_object(sub_item_object) for sub_item_object in item_object]))
    elif 'tag' in item_object:
        return tags_dict[item_object['tag']]
    elif 'item' in item_object:
        return {item_object['item'], }
    else:
        raise Exception(f'unknown object type: {item_object}')
```

```python
items = set(itertools.chain.from_iterable(items_from_item_object(item_object) for item_object in item_objects))
```

```python
len(items)
```

```python
item_lookup = list(items)
item_reverse_lookup = { item: i for i, item in enumerate(item_lookup) }
EMPTY_TOKEN = len(items)

def encode_item(item):
    if item == 'EMPTY':
        return EMPTY_TOKEN

    return item_reverse_lookup[item]

def decode_token(token):
    if token == EMPTY_TOKEN:
        return 'EMPTY'

    return item_lookup[token]
```

```python
print(encode_item('minecraft:acacia_planks'))
print(decode_token(30))
```

```python
shaped_recipes[7]
```

```python
def pad_pattern(pattern):
    if len(pattern) < 3:
       return [*pad_pattern([' ' * len(pattern[0]), *pattern]), *pad_pattern([*pattern, ' ' * len(pattern[0])])]
    elif len(pattern[0]) < 3:
        return [*pad_pattern([' ' + row for row in pattern]), *pad_pattern([row + ' ' for row in pattern])]
    else:
        return [pattern]

def dedup_padded_patterns(patterns):
    stringified = set('\n'.join(pattern) for pattern in patterns)
    return [pattern.split('\n') for pattern in stringified]

```

```python
dedup_padded_patterns(pad_pattern(shaped_recipes[7]['pattern']))
```

```python
def get_token_options(recipe):
    key = { k: items_from_item_object(item_object) for k, item_object in recipe['key'].items() }
    def symbol_to_tokens(symbol):
        if symbol == ' ':
            return [EMPTY_TOKEN]
        return [encode_item(item) for item in key[symbol]]
    return [
        [symbol_to_tokens(symbol) for symbol in row]
        for row in recipe['pattern']
    ]
```

```python
for i, recipe in enumerate(shaped_recipes):
    exit_loop = False
    for item_object in recipe['key'].values():
        if len(items_from_item_object(item_object)) > 1:
            print(i, recipe)
            exit_loop = True
            break
    if exit_loop:
        break
```

```python
get_token_options(shaped_recipes[32])
```

```python
def two_d_product(list_of_list_of_lists):
    flattened = itertools.chain.from_iterable(list_of_list_of_lists)
    possibilities = itertools.product(*flattened)
    return map(lambda pattern: [list(chunk) for chunk in itertools.batched(pattern, 3)], possibilities)
```

```python
possibilities = two_d_product(get_token_options(shaped_recipes[32]))
```

```python
#sum(1 for _ in possibilities)
```

```python
import math
def num_variant_recipes_padded(padded_recipe):
    options = get_token_options(padded_recipe)
    return math.prod(len(opts) for opts in itertools.chain.from_iterable(options))


def num_variant_recipes(recipe):
    return sum(
        num_variant_recipes_padded({**recipe, 'pattern': padded_pattern})
        for padded_pattern in dedup_padded_patterns(pad_pattern(recipe['pattern']))
    )
```

```python
sum(num_variant_recipes(recipe) for recipe in shaped_recipes[:103] + shaped_recipes[104:])
```

```python
max(enumerate(shaped_recipes), key=lambda tuple: num_variant_recipes(tuple[1]))
```

```python
from collections import defaultdict

variant_counts = defaultdict(list)
for recipe in shaped_recipes:
    variant_counts[num_variant_recipes(recipe)].append(recipe)

variant_count_frequences = { k: len(v) for k, v in dict(variant_counts).items() }
```

```python
frequencies_sorted = sorted([(k, v) for k, v in variant_count_frequences.items()], key=lambda item: item[0])
frequencies_sorted
```

```python
import torch
cummulative_variants = torch.tensor(list(itertools.accumulate(item[0] * item[1] for item in frequencies_sorted)))
cummulative_recipes = torch.tensor(list(itertools.accumulate(item[1] for item in frequencies_sorted)))
paired = torch.stack([cummulative_recipes, cummulative_variants]).T
paired
```

```python
import matplotlib.pyplot as plt

def gini_coefficient(series_tensor):
    expected_proportions = series_tensor[:, 0] / series_tensor[-1, 0]
    proportion_of_expected_proportion = series_tensor[:, 1] / (series_tensor[-1, 1] * expected_proportions)
    pair_width = series_tensor[:, 0] - torch.cat([torch.tensor([0.0]), series_tensor[:, 0]])[:-1]
    error_by_pair = pair_width * (-proportion_of_expected_proportion + 1)
    return 1 -error_by_pair.sum(dim=0) / series_tensor[-1, 0]

gini_coeffecients = [gini_coefficient(paired[0:i + 1].float()) for i in range(paired.shape[0])]

#fig, ax = plt.subplots()

#ax.plot(cummulative_recipes.tolist(), gini_coeffecients)
#ax.bar(cummulative_recipes.tolist(), gini_coeffecients)

#ax.set_yscale('log')

"""
Notable cutoff points:
recipes, variants, gini, max variants/recipe
(529, 1256, 0.58111, 12)
(572, 57904, 0.046888, 2662)
(589, 8.8528e8, 0.0069014, 2.1436e8)
(590, 3.2432e9, 0.0035787, 2.3579e9)
"""
torch.cat([paired.float(), torch.tensor(gini_coeffecients).view(-1, 1), torch.tensor(frequencies_sorted)[:, 0].view(-1, 1)], dim=-1)
```

```python
[recipe['result']['item'] for recipe in shaped_recipes if num_variant_recipes(recipe) == 6]
```

```python
result_items = list(set(recipe['result']['item'] for recipe in shaped_recipes))
result_item_reverse_lookup = { item: i for i, item in enumerate(result_items)}
len(result_items)
```

```python
import json
with open('tokenizer/inputs.json', 'w', encoding='utf-8') as f:
    f.write(json.dumps(item_lookup))

with open('tokenizer/results.json', 'w', encoding='utf-8') as f:
    f.write(json.dumps(result_items))
```

```python
import sys
dataset_sizes = [
    ('tiny', 12),
    ('small', 2662),
    ('medium', 214358881),
    ('large', sys.maxsize),
]
```

```python
def batch_write_strings(f, strings, batch_size):
    while True:
        batch = list(itertools.islice(strings, batch_size))
        joined = ''.join(batch)
        f.write(joined)
        if len(batch) < batch_size:
            break

def get_lines(filtered_recipes):
    total_variants = sum(num_variant_recipes(recipe) for recipe in filtered_recipes)
    i = 0
    for recipe in filtered_recipes:
        for padding in dedup_padded_patterns(pad_pattern(recipe['pattern'])):
            variants = two_d_product(get_token_options({**recipe, 'pattern': padding}))
            for variant in variants:
                json_line = json.dumps({
                    'result': result_item_reverse_lookup[recipe['result']['item']],
                    'recipe': variant,
                })
                yield json_line + '\n'
                i += 1
                if i % (total_variants // 100) == 0 and i > 10_000:
                    print(i * 100 / total_variants)

for dataset_name, max_variants_per_base in dataset_sizes:
    print(dataset_name)
    filtered_recipes = list(filter(lambda recipe: num_variant_recipes(recipe) <= max_variants_per_base, shaped_recipes))
    with open(f'/home/kobyjl/nobackup/autodelete/cs674/final/data/{dataset_name}.jsonl', 'w', encoding='utf-8') as f:
        batch_write_strings(f, get_lines(filtered_recipes), 1_000_000)
```

```python
list(two_d_product(get_token_options(next(filter(lambda recipe: num_variant_recipes(recipe) <= 12, shaped_recipes)))))
```

```python
with open('data/tiny.jsonl', 'r', encoding='utf-8') as f:
    loaded = json.loads(next(f))
    print({'result': result_items[loaded['result']], 'recipe': loaded['recipe']})
```


