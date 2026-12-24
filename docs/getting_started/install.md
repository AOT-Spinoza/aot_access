# Installation

Install from a working copy of the repository:

```bash
git clone <repo-url>
cd aot_access
pip install -e .
```

Python 3.9 or newer is needed. PyTorch is optional; only
{meth}`~AOTaccess.subject.AOTSubject.to_torch_dataset` and a few experimental
readers use it.

For the tests add `[dev]`, for building this site `[docs]`:

```bash
pip install -e ".[dev,docs]"
```

## Where the data are

On the lab's cluster nothing has to be set up. With a copy of the dataset, give
its root folder:

```python
from AOTaccess.config import Config
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1, config=Config(root_dir="/path/to/dataset"))
```

{doc}`../user_guide/config_and_paths` explains the other options and lists the
folders.
