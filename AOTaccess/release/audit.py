"""Walk the dataset, apply the release rules and count.

:func:`walk` lists the files of the stores with the rule that decides about
each; :func:`audit` adds them up per rule and collects what is wrong:
unclassified files, empty files, links that cannot be published and folders
that cannot be read. Only names, sizes and links are looked at, never contents.
"""

import os
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from AOTaccess.errors import DataNotFoundError
from AOTaccess.naming import fmt_sub
from AOTaccess.release.rules import DATASET, EXCLUDE, load_rules

#: One thing found on disk. ``path`` is relative to the dataset root, ``rule``
#: the deciding :class:`~AOTaccess.release.rules.Rule` or ``None``. ``kind``:
#: ``"file"``; ``"skipped"``, an excluded folder that was not listed;
#: ``"unknown"``, a folder outside every store that no rule names; or a problem,
#: ``"bad link"`` or ``"unreadable"``.
Entry = namedtuple("Entry", ["store", "path", "kind", "size", "rule"])


def _list_folder(folder, root):
    """``(folders, files, problems)`` directly in ``folder``.

    ``files`` are ``(name, size, target)``. A link to a file inside the dataset
    counts as a file with the size of its ``target``, because that is what a copy
    would hold; for anything else ``target`` is ``None``.
    """
    folders, files, problems = [], [], []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.is_symlink():
                    target = Path(os.path.realpath(entry.path))
                    if target.is_file() and root in target.parents:
                        files.append((entry.name, target.stat().st_size,
                                      target.relative_to(root).as_posix()))
                    else:
                        problems.append((entry.name, "bad link"))
                elif entry.is_dir():
                    folders.append(entry.name)
                else:
                    files.append((entry.name, entry.stat().st_size, None))
    except OSError:
        problems.append(("", "unreadable"))
    return sorted(folders), sorted(files), sorted(problems)


def walk(root, rules, stores=None, subjects=None, prune=True, workers=16):
    """Yield an :data:`Entry` for every file of the dataset.

    Parameters:
        root: The dataset root.
        rules: A :class:`~AOTaccess.release.rules.Rules`.
        stores: Store names to walk (default: all). ``"dataset"`` is what lies
            outside the other stores.
        subjects: If given, folders of other subjects are passed over.
        prune: Skip excluded folders marked ``prune`` instead of listing them.
        workers: Number of folders listed at the same time.
    """
    root = Path(os.path.realpath(root))
    wanted = None if subjects is None else {f"sub-{fmt_sub(s)}" for s in subjects}
    store_roots = {r for r in rules.roots.values() if r}

    with ThreadPoolExecutor(workers) as pool:
        for store in stores or rules.roots:
            top = rules.roots[store]
            if not (root / top).is_dir():
                raise DataNotFoundError(f"Store '{store}' not found: {root / top}")
            level = [""]                      # folders relative to the store
            while level:
                listed = pool.map(lambda f: _list_folder(root / top / f, root), level)
                below = []
                for folder, (folders, files, problems) in zip(level, listed):
                    inside = folder + "/" if folder else ""
                    prefix = f"{top}/{inside}" if top else inside
                    for name, kind in problems:
                        yield Entry(store, prefix + name, kind, 0,
                                    rules.match(store, inside + name))
                    for name, size, target in files:
                        rule = rules.match(store, inside + name)
                        kind = "file"
                        if (target and rules.is_publishable(rule)
                                and not rules.is_publishable(rules.classify(target))):
                            kind = "bad link"     # it would publish what stays behind
                        yield Entry(store, prefix + name, kind, size, rule)
                    for name in folders:
                        path = inside + name
                        if store == DATASET:
                            if path in store_roots:
                                continue      # walked as a store of its own
                            if any(r.startswith(path + "/") for r in store_roots):
                                below.append(path)
                                continue
                        elif wanted and name.startswith("sub-") and name not in wanted:
                            continue
                        rule = rules.folder_rule(store, path)
                        if rule and rule.prune and prune:
                            yield Entry(store, prefix + name, "skipped", 0, rule)
                        elif store == DATASET and rule is None:
                            yield Entry(store, prefix + name, "unknown", 0, None)
                        else:
                            below.append(path)
                level = below


@dataclass
class Audit:
    """The outcome of :func:`audit`.

    ``files``, ``bytes`` and ``skipped`` (folders that were not listed) are
    keyed by ``(store, rule id)``.
    """

    files: Counter = field(default_factory=Counter)
    bytes: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    unclassified: List[str] = field(default_factory=list)
    problems: List[Tuple[str, str]] = field(default_factory=list)
    publishable: Dict[str, int] = field(default_factory=lambda: {"files": 0, "bytes": 0})

    @property
    def passed(self):
        """True when every file has a rule and nothing could not be looked at."""
        return not self.unclassified and not self.problems


def audit(root, rules=None, publishable_list=None, **walk_options):
    """Apply the release rules to the dataset under ``root``.

    Parameters:
        root: The dataset root.
        rules: A parsed rule file; the packaged one by default.
        publishable_list: If given, the paths of all publishable files are
            written here, one per line, relative to ``root``. Files that wait on
            a blocking open point are left out. If the audit does not pass, no
            list is kept.
        walk_options: Passed on to :func:`walk`.

    Returns:
        Audit
    """
    rules = rules or load_rules()
    result = Audit()
    unfinished = None
    if publishable_list is not None:
        publishable_list = Path(publishable_list)
        unfinished = publishable_list.with_name(publishable_list.name + ".unfinished")
        publishable_list.unlink(missing_ok=True)      # an older list must not pass for a new one
    listing = open(unfinished or os.devnull, "w", encoding="utf-8")
    try:
        with listing:
            for entry in walk(root, rules, **walk_options):
                rule = entry.rule
                excluded = rule is not None and rule.action == EXCLUDE
                if entry.kind in ("bad link", "unreadable"):
                    if not excluded:
                        result.problems.append((entry.kind, entry.path))
                elif rule is None:
                    folder = "/" if entry.kind == "unknown" else ""
                    result.unclassified.append(entry.path + folder)
                elif entry.kind == "skipped":
                    result.skipped[entry.store, rule.id] += 1
                else:
                    result.files[entry.store, rule.id] += 1
                    result.bytes[entry.store, rule.id] += entry.size
                    if not entry.size and not excluded:
                        result.problems.append(("empty file", entry.path))
                    if rules.is_publishable(rule):
                        result.publishable["files"] += 1
                        result.publishable["bytes"] += entry.size
                        listing.write(entry.path + "\n")
        if unfinished and result.passed:
            unfinished.replace(publishable_list)
    finally:
        if unfinished and unfinished.exists():
            unfinished.unlink()
    return result
