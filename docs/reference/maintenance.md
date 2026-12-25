# Maintaining the dataset

Two commands check the dataset itself. Both only read, and both can run while
others work with the data.

| Question | Command |
|---|---|
| Is everything there that should be? | `python -m AOTaccess.coverage` |
| What may be published, and what not? | `aot-release audit` |

Run both after data were added, moved or cleaned up.

## Is the dataset complete?

```bash
python -m AOTaccess.coverage                                   # everything, about a minute
python -m AOTaccess.coverage --store eyetracking --sub 6       # one store, one subject
python -m AOTaccess.coverage --csv coverage.csv                # the full table as a file
```

The second command prints:

```text
                  expected  found  gaps  known_gaps
store       kind                                   
eyetracking runs       480    476     0           1
```

below it a list of what is not checked, and then:

```text
Known gaps
      store kind  subject session  n_expected  n_found                                                    reason
eyetracking runs        6       9          40       36 never converted; its recording is in BIDS (cause unknown)

No new gaps.
No unknown entries.
```

- **New gaps** are files that should exist and do not, or are empty.
- **Known gaps** are missing too, but somebody looked into them and wrote down
  the reason.
- **Unknown entries** are files and folders at the top of a store that nobody has
  described yet. New data show up here first.

The command ends with exit code 0 if there are neither new gaps nor unknown
entries, 1 if there are, and 2 if it could not run.

What should exist is written in `AOTaccess/coverage.py`: the design of the study
at the top, then one function per store. It is never derived from the disk,
because a check that learns from the disk cannot notice a loss. If a gap turns
out to be explained, add it to `KNOWN_GAPS` with the reason. The check looks at
names and sizes and does not open the files.

## What may be published?

```bash
aot-release audit                                  # everything, about a minute
aot-release audit --store eyetracking              # one store
aot-release audit --write-list files.txt           # also write the list of files
```

Without an installed package use `python -m AOTaccess.release audit`. For the
eye-tracking store it prints:

```text
eyetracking  (derivatives/eyetracking)
  publish dataset_files                             5 files, 0.0 GiB
  publish runs                                  3,836 files, 6.7 GiB

Open points

To be published:  3,841 files, 6.7 GiB
  of which clear: 3,841 files, 6.7 GiB (the rest waits on an open point)
Left out:         0 files, 0.0 GiB
Every file has a rule.
```

The rules are in `AOTaccess/release/rules.yml`, which explains its own syntax at
the top. In short:

- A file is published if a rule names it, and left out if a rule gives a reason.
  In each store the first rule that fits decides.
- A file that no rule covers is **unclassified** and makes the audit fail. A new
  kind of file is thus looked at by a person before it goes out.
- An **open point** is a question that somebody still has to answer. If it says
  `blocks: true`, its files stay off the list until the point is removed.
- The audit also fails for empty files and for links to something that is not
  published.

The audit never uploads anything. It judges files by name and size, not by their
content. Tests check samples of the content, and somebody has to look at every
new kind of file.

`--write-list` writes one path per line, and only if the audit passes.

## Adding a store

A new folder under `derivatives/` needs four entries. The first two make it
readable, the others make the checks know it; tests fail while one is missing.

1. `AOTaccess/settings.yml`: `paths.<key>` with the full path.
2. `AOTaccess/config.py`: the same key in `_RELATIVE_LAYOUT`, with the path under
   the dataset root.
3. `AOTaccess/release/rules.yml`: the store with its root and at least one rule.
4. `AOTaccess/coverage.py`: a function that lists the expected files, and the
   names at the top of the store in `KNOWN_ENTRIES`.

Then write an access class that asks `config.path("<key>")` for its folder (see
{doc}`contributing`), and run both commands.

New files in a store that exists already need steps 3 and 4 only.

## When data are replaced

Names, spaces and file locations of ROIs and localizer maps come from the
manifests, so the readers follow a new version by themselves. The coverage check
does not, on purpose:

- **ROIs in another MNI template**: set `MNI_TEMPLATE` and `MNI_RESOLUTION` at the
  top of `coverage.py`.
- **A new atlas in the ROI library**: describe its regions there too, next to
  `SURFACE_ATLASES`.

One change is coming: 7T maps on the functional grids and on the surfaces. Add
these files to the function `_anatomy`. The release rules already know them.

## Running the tests

```bash
pytest                      # everything
pytest -m "not cluster"     # without the dataset
```

The tests marked `cluster` read the real dataset. They run the two checks above,
compare the spaces with each other, and are skipped where the dataset is not
mounted.
