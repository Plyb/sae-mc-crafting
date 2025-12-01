```python
from load_lib import load_tiny, load_small
```

```python
tiny = load_tiny()
embeddings = next(tiny.embedding.parameters()).cpu().detach().numpy()
embeddings
```

```python
from sklearn.manifold import TSNE
tsne = TSNE()
tsne_results = tsne.fit_transform(embeddings)
```

```python
def get_icons():
    import os
    icons_dir = "/home/kobyjl/cs674/final/data/icons/item"
    return [os.path.splitext(f)[0] for f in os.listdir(icons_dir) if f.endswith('.png')]
```

```python
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

def imscatter(x, y, images, ax=None, zoom=1):
    if ax is None:
        ax = plt.gca()
    artists = []
    for x0, y0, image in zip(x, y, images):
         try:
             image = plt.imread(image)
         except TypeError:
             # Likely already an array...
             pass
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
#plt.scatter(x, y)
#plt.show()
```

