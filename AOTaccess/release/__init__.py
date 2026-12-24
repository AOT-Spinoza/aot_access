"""What of the dataset is published, and a check that every file is accounted for.

``rules.yml`` is the single place that says which files go public and why the
others stay behind. :mod:`.rules` reads it and decides about paths,
:mod:`.audit` walks the dataset and applies it, and :mod:`.cli` is the
``aot-release`` command. Nothing in this package changes or uploads data.
"""
