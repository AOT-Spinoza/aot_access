# Discovery

These functions tell what a copy of the dataset holds, so that you never have to
guess an identifier. They read the folders and manifests; nothing is hard-coded.

```python
from AOTaccess import discovery

discovery.subjects()              # [1, 2, 3, 4, 5, 6, 7, 8]
discovery.sessions(sub=1)         # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 'fLocDur']
discovery.runs(sub=1, ses=1)      # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
len(discovery.videos(sub=1))      # 2160
discovery.atlases()[:3]           # ['wang_2015', 'glasser_2016', 'rosenke_2021']
len(discovery.rois(subject=1))    # 557, all atlases together
discovery.localizers()            # ['floc', 'prf', 'time']
```

- Main-task sessions are integers, localizer sessions are names.
- `runs` gives the runs that were **analysed**, in their order within the
  session. A few runs were stopped in the scanner and repeated; those are in the
  raw data but not in this list.
- What is absent gives an empty list, not an error.

Every function takes `config=Config(...)` to look at a copy in another place.
