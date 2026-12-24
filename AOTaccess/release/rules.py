"""Read ``rules.yml`` and decide, for one path, whether it is published.

Nothing here touches the dataset: the functions take paths as text. In every
store the first matching rule decides, and a path that no rule matches is
unclassified (``None``), which the audit reports as an error.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from AOTaccess.config import _RELATIVE_LAYOUT
from AOTaccess.errors import ConfigError

PUBLISH = "publish"
EXCLUDE = "exclude"
#: The store that holds everything outside the other stores.
DATASET = "dataset"
RULES_FILE = Path(__file__).resolve().parent / "rules.yml"

_RULE_KEYS = {"id", PUBLISH, EXCLUDE, "ignore_case", "prune", "why", "open"}
_POINT_KEYS = {"for", "blocks", "default", "question"}


def expand_braces(pattern):
    """All strings a pattern with ``{a,b}`` choices stands for (nesting allowed)."""
    start = pattern.find("{")
    if start < 0:
        if "}" in pattern:
            raise ConfigError(f"Unbalanced braces in pattern {pattern!r}")
        return [pattern]
    depth, choices, begin = 0, [], start + 1
    for i in range(start, len(pattern)):
        char = pattern[i]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        if (char == "," and depth == 1) or depth == 0:
            choices.append(pattern[begin:i])
            begin = i + 1
        if depth == 0:
            break
    else:
        raise ConfigError(f"Unbalanced braces in pattern {pattern!r}")
    return [
        whole
        for choice in choices
        for whole in expand_braces(pattern[:start] + choice + pattern[begin:])
    ]


def compile_pattern(pattern, ignore_case=False):
    """A path pattern as a regular expression for the whole path.

    ``*`` and ``?`` stay within one folder, ``**/`` is any number of folders
    (also none) and a trailing ``**`` is everything below.
    """
    wildcards = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
    alternatives = [
        "".join(
            wildcards.get(token) or re.escape(token)
            for token in re.findall(r"\*\*/|\*\*|\*|\?|[^*?]+", plain)
        )
        for plain in expand_braces(pattern)
    ]
    flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
    return re.compile("(?:" + "|".join(alternatives) + r")\Z", flags)


@dataclass(frozen=True)
class Rule:
    """One line of ``rules.yml``."""

    id: str
    action: str           # PUBLISH or EXCLUDE
    pattern: str
    prune: bool = False   # exclude only: the folder is skipped, not listed
    why: str = ""         # the reason for an exclude
    open: Tuple[str, ...] = ()     # names of the open points that hang on this rule
    regex: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class OpenPoint:
    """A question that a person still has to answer."""

    name: str
    audience: str         # who answers it
    default: str          # what the rules do in the meantime
    question: str
    blocks: bool = False  # True: its files are not publishable until it is settled


@dataclass
class Rules:
    """The parsed rule file."""

    stores: Dict[str, List[Rule]]      # in the order in which they are tried
    roots: Dict[str, str]              # store -> path under the dataset root
    open_points: Dict[str, OpenPoint]

    def store_of(self, path):
        """``(store, path within the store)`` for a path under the dataset root."""
        path = str(path).strip("/")
        for store, root in sorted(self.roots.items(), key=lambda kv: -len(kv[1])):
            if root and path.startswith(root + "/"):
                return store, path[len(root) + 1:]
        return DATASET, path

    def match(self, store, path):
        """The rule that decides about ``path`` (relative to the store), or ``None``."""
        for rule in self.stores[store]:
            if rule.regex.match(path):
                return rule
        return None

    def classify(self, path):
        """The rule that decides about a path under the dataset root, or ``None``."""
        return self.match(*self.store_of(path))

    def folder_rule(self, store, folder):
        """The rule for whatever a folder may hold: a file of unknown name in it."""
        return self.match(store, folder + "/\0")

    def is_publishable(self, rule):
        """True when a rule publishes its files and no open point holds them back."""
        if rule is None or rule.action != PUBLISH:
            return False
        return not any(self.open_points[name].blocks for name in rule.open)


def _parse_rule(raw, where, open_points):
    if not isinstance(raw, dict) or not raw.get("id"):
        raise ConfigError(f"{where}: a rule needs an id, got {raw!r}")
    where = f"{where}, rule {raw['id']!r}"
    unknown = set(raw) - _RULE_KEYS
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    actions = [a for a in (PUBLISH, EXCLUDE) if a in raw]
    if len(actions) != 1:
        raise ConfigError(f"{where}: needs either 'publish' or 'exclude'")
    action = actions[0]
    if action == EXCLUDE and not raw.get("why"):
        raise ConfigError(f"{where}: an exclude needs a reason ('why')")
    if action == PUBLISH and raw.get("prune"):
        raise ConfigError(f"{where}: only an exclude can be pruned")
    points = raw.get("open") or []
    points = (points,) if isinstance(points, str) else tuple(points)
    for name in points:
        if name not in open_points:
            raise ConfigError(f"{where}: unknown open point {name!r}")
    return Rule(
        id=raw["id"], action=action, pattern=raw[action],
        prune=bool(raw.get("prune")), why=raw.get("why", ""), open=points,
        regex=compile_pattern(raw[action], bool(raw.get("ignore_case"))),
    )


def _parse_rules(raw_rules, where, open_points):
    rules = [_parse_rule(raw, where, open_points) for raw in raw_rules]
    ids = [rule.id for rule in rules]
    double = sorted({i for i in ids if ids.count(i) > 1})
    if double:
        raise ConfigError(f"{where}: rule ids used twice: {double}")
    return rules


def load_rules(path=RULES_FILE):
    """Read and check a rule file.

    Every store of :mod:`AOTaccess.config` has to have rules, under the same
    path, so that a store the API can read is never forgotten here.
    """
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read the release rules {path}: {exc}") from exc

    open_points = {}
    for name, raw in (data.get("open_points") or {}).items():
        if set(raw) - _POINT_KEYS or not raw.get("question"):
            raise ConfigError(f"{path}: open point {name!r} needs a question and "
                              f"only the keys {sorted(_POINT_KEYS)}")
        open_points[name] = OpenPoint(
            name=name, audience=raw.get("for", ""), default=raw.get("default", ""),
            question=" ".join(raw["question"].split()), blocks=bool(raw.get("blocks")),
        )

    stores, roots = {}, {}
    for store, body in data["stores"].items():
        roots[store] = "" if body["root"] == "." else body["root"].strip("/")
        stores[store] = _parse_rules(
            (data.get("global_rules") or []) + (body["rules"] or []),
            f"{path}, store {store!r}", open_points,
        )
    if roots != {k: "" if v == "." else v for k, v in _RELATIVE_LAYOUT.items()}:
        raise ConfigError(
            f"{path}: the stores and their roots must be those of AOTaccess.config: "
            f"{_RELATIVE_LAYOUT}"
        )
    return Rules(stores=stores, roots=roots, open_points=open_points)
