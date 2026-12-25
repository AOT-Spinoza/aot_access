# Error handling

Missing data raises an error; no reader returns `None`. All errors of the package
derive from {class}`~AOTaccess.errors.AOTAccessError`, so one `except` catches
them.

## Missing data

{class}`~AOTaccess.errors.DataNotFoundError` names the file that was looked for
and what you asked for. It is also a `FileNotFoundError`.

```python
from AOTaccess.errors import DataNotFoundError
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
try:
    betas = sub.get_betas(ses=99)
except DataNotFoundError as error:
    print(error)
# GLMsingle session betas not found: .../derivatives/glmsingle/per_session/sub-001/ses-99/...
```

{class}`~AOTaccess.errors.EmptyROIError` is a `DataNotFoundError` too. It means
that an ROI exists by name, but has no voxel or vertex in the file asked for; see
{doc}`rois_and_groupings`.

## Wrong arguments

Arguments that cannot work raise a `ValueError` that says what is possible:

```python
try:
    sub.get_betas(1, hemi="L")
except ValueError as error:
    print(error)
```

Other examples are an ROI together with a mask, a mask that contains NaN, an
unknown atlas or map, a pRF parameter that the model does not have, and a
selection without any voxel.

## Wrong configuration

{class}`~AOTaccess.errors.ConfigError` means that the settings file is missing or
does not name the store:

```python
from AOTaccess.config import Config
from AOTaccess.errors import ConfigError

try:
    Config().path("not-a-store")
except ConfigError as error:
    print(error)
```
