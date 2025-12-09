```python
from load_lib import load_tiny, load_small
```

```python
tiny = load_tiny()
small = load_small()
embeddings = next(small.embedding.parameters()).cpu().detach().numpy()
embeddings
```

```python
from sklearn.manifold import TSNE
tsne = TSNE()
tsne_results = tsne.fit_transform(embeddings)
```

```python
from train_lib import Tokenizer
tokenizer = Tokenizer()
len(tokenizer.input_item_lookup)
```

```python
image_names = [f'{input_item_name[len('minecraft:'):]}.png' for input_item_name in tokenizer.input_item_lookup]
```

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

def imscatter(x, y, images, ax=None, zoom=1):
    if ax is None:
        ax = plt.gca()
    artists = []
    for x0, y0, image in zip(x, y, images):
        try:
            image_path = f'/home/kobyjl/cs674/final/data/icons/item/{image}'
            image = plt.imread(image_path)
        except FileNotFoundError:
            try:
                image_path = f'/home/kobyjl/cs674/final/data/icons/block/{image}'
                image = plt.imread(image_path)
            except FileNotFoundError:
                image_path = '/home/kobyjl/cs674/final/data/icons/item/barrier.png'
                image = plt.imread(image_path)
        image = image[:16, :16]
        im = OffsetImage(image, zoom=zoom)
        ab = AnnotationBbox(im, (x0, y0), xycoords='data', frameon=False)
        artists.append(ax.add_artist(ab))
    ax.update_datalim(np.column_stack([x, y]))
    ax.autoscale()
    return artists
```

```python
import matplotlib.pyplot as plt

x, y = tsne_results[:,0], tsne_results[:,1]
#imscatter(x, y, image_names)
#plt.show()
```

```python
from train_lib import Tags
tags = Tags(tokenizer)
#tokenizer.reverse_result_item_lookup['minecraft:acacia_log']
next(iter(tags.items_to_tags.items()))
```

```python
def has_shared_tags(a: str, b: str, tags: Tags):
    a_tags = tags.items_to_tags[a]
    b_tags = tags.items_to_tags[b]

    return any(set(a_tags) & set(b_tags))
has_shared_tags('minecraft:acacia_log', 'minecraft:stripped_acacia_log', tags)
```

```python
norms = np.linalg.norm(embeddings, axis=-1)
#plt.hist(norms)
```

```python
def average_shared_tag_distance(embeddings, tokenizer, tags):
    total_dist = 0
    num_shared = 0
    for i, a in enumerate(embeddings):
        for j, b in enumerate(embeddings):
            a_name = tokenizer.input_item_lookup[i]
            b_name = tokenizer.input_item_lookup[j]
            if has_shared_tags(a_name, b_name, tags):
                total_dist += np.linalg.norm(a - b)
                num_shared += 1
    return total_dist / num_shared
def average_distance(embeddings):
    total_dist = 0
    for a in embeddings:
        for b in embeddings:
            total_dist += np.linalg.norm(a - b)
    return total_dist / (embeddings.shape[0] ** 2)
print(average_shared_tag_distance(embeddings, tokenizer, tags))
print(average_distance(embeddings))
```

```python
# relevant: cobble/blackstone, wool
np.linalg.norm(
    embeddings[tokenizer.reverse_input_item_lookup['minecraft:blue_wool']] - \
    embeddings[tokenizer.reverse_input_item_lookup['minecraft:black_wool']]
)
```

