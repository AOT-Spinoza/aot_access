"""The ``aot-release`` command.

``aot-release audit`` walks the dataset, applies ``rules.yml`` and reports what
would be published, what stays behind and why, which questions are open and
which files no rule covers. It exits with 1 if there are any of the latter. It
only reads names and sizes, and never uploads.
"""

import argparse
import posixpath
import sys
from collections import Counter

from AOTaccess.config import Config
from AOTaccess.errors import AOTAccessError
from AOTaccess.release.audit import audit
from AOTaccess.release.rules import RULES_FILE, load_rules

#: How many folders with unclassified files and how many problems are printed.
SHOWN = 40


def _gib(n_bytes):
    return f"{n_bytes / 2**30:,.1f} GiB"


def _amount(result, keys):
    """``"12 files, 3.4 GiB"`` for some rules, noting folders that were skipped."""
    files = sum(result.files[k] for k in keys)
    text = f"{files:,} files, {_gib(sum(result.bytes[k] for k in keys))}"
    skipped = sum(result.skipped[k] for k in keys)
    if skipped:
        noun = "folder" if skipped == 1 else "folders"
        text = f"{skipped} {noun} not listed" + (f"; {text}" if files else "")
    return text


def format_report(result, rules):
    """The audit as text."""
    lines = []
    for store, store_rules in rules.stores.items():
        rows = [
            (rule, _amount(result, [(store, rule.id)])) for rule in store_rules
            if result.files[store, rule.id] or result.skipped[store, rule.id]
        ]
        if not rows:
            continue
        lines.append(f"\n{store}  ({rules.roots[store] or 'outside the stores'})")
        for rule, amount in rows:
            note = rule.why if rule.action == "exclude" else ""
            if rule.open:
                note = f"{note} [open: {', '.join(rule.open)}]".strip()
            lines.append(f"  {rule.action:8}{rule.id:24}{amount:>34}  {note}".rstrip())

    lines.append("\nOpen points")
    for point in rules.open_points.values():
        keys = [(s, r.id) for s, rs in rules.stores.items() for r in rs if point.name in r.open]
        if not any(result.files[k] or result.skipped[k] for k in keys):
            continue
        held = "; held back until settled" if point.blocks else ""
        lines.append(f"  {point.name} (for: {point.audience}): {_amount(result, keys)}{held}")
        lines.append(f"      now: {point.default}")
        lines.append(f"      {point.question}")

    if result.problems:
        lines.append(f"\n{len(result.problems)} files, links or folders that cannot be published as they are")
        lines += [f"  {kind}: {path}" for kind, path in result.problems[:SHOWN]]
    if result.unclassified:
        lines.append(f"\n{len(result.unclassified):,} unclassified: add a rule for them in {RULES_FILE}")
        folders = Counter(posixpath.dirname(path) for path in result.unclassified)
        example = {posixpath.dirname(path): path for path in reversed(result.unclassified)}
        for folder, n in list(folders.items())[:SHOWN]:
            lines.append(f"  {example[folder]}" + (f"  and {n - 1:,} more there" if n > 1 else ""))
        if len(folders) > SHOWN:
            lines.append(f"  ... and {len(folders) - SHOWN:,} more folders")

    published = [(s, r.id) for s, rs in rules.stores.items() for r in rs if r.action == "publish"]
    excluded = [(s, r.id) for s, rs in rules.stores.items() for r in rs if r.action == "exclude"]
    lines.append(f"\nTo be published:  {_amount(result, published)}")
    lines.append(f"  of which clear: {result.publishable['files']:,} files, "
                 f"{_gib(result.publishable['bytes'])} (the rest waits on an open point)")
    lines.append(f"Left out:         {_amount(result, excluded)}")
    lines.append("Every file has a rule." if result.passed else "FAILED: see above.")
    return "\n".join(lines)


def _parser(stores):
    parser = argparse.ArgumentParser(prog="aot-release", description=__doc__.split("\n\n")[1])
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("audit", help="check the dataset against the release rules")
    cmd.add_argument("--root", help="dataset root (default: the one in settings.yml)")
    cmd.add_argument("--store", action="append", choices=stores,
                     help="only this store; may be repeated")
    cmd.add_argument("--sub", action="append", type=int, metavar="N",
                     help="pass over the folders of other subjects; may be repeated")
    cmd.add_argument("--measure-excluded", action="store_true",
                     help="also list the excluded folders, to know their size (slow)")
    cmd.add_argument("--write-list", metavar="FILE",
                     help="write the paths of the files that are clear to be published, "
                          "if the audit passes")
    cmd.add_argument("--workers", type=int, default=16,
                     help="folders listed at the same time (default: 16)")
    return parser


def main(argv=None):
    """Run the command; returns the exit status."""
    try:
        rules = load_rules()
        args = _parser(list(rules.stores)).parse_args(argv)
        result = audit(
            args.root or Config().path("dataset"), rules,
            publishable_list=args.write_list, stores=args.store, subjects=args.sub,
            prune=not args.measure_excluded, workers=args.workers,
        )
    except AOTAccessError as exc:
        print(f"aot-release: {exc}", file=sys.stderr)
        return 2
    print(format_report(result, rules))
    return 0 if result.passed else 1
