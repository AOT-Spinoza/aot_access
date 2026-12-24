"""Manifest-driven access to the AOT localizer derivatives.

A "localizer" is an auxiliary functional-mapping experiment: pRF retinotopy
(``prf``), the fLoc category localizer (``floc``) and the duration mapper
(``time``).
Localizer sessions are preprocessed and modelled through the *shared* pipelines
(``aot_prep``, ``glmsingle``); only the final analysis products are
localizer-specific and live under ``derivatives/localizers/<name>/``.

Each localizer carries its own ``manifest.yaml`` — localizers are diverse, so
manifests are kept separate. A manifest declares the localizer's subjects,
result maps, default parameters, and path templates. ``LocalizerAccess``
resolves every path from those manifests; no per-localizer layout is hard-coded
here, so a new localizer is added by dropping its folder + manifest, with no
code change. See ``schemas/localizer-manifest.example.yaml`` for the structure.
A folder counts as a localizer only if the ``localizer:`` name in its manifest
is the folder's own name, so copies and backups of a store are never listed.

The measured responses are also available in the 170k HCP space (folder
``localizers/cifti``, the same locations as the main-task CIFTI betas)::

    loc = LocalizerAccess()
    trials = loc.read_trials("floc", 1)
    betas = loc.read_betas("floc", 1, structure="cortex", hemi="L")
    faces = betas[trials["domain"] == "faces"].mean(axis=0)

    means = loc.read_betas("time", 1, mean=True)     # rows: loc.conditions("time")
    bold, seconds = loc.read_timeseries("prf", 1)    # baseline is 100, not 0
    space = Grayordinates.from_file(loc.cifti_path("floc", 1, "betas"))
"""

import json

import yaml
import numpy as np
import nibabel as nib
import pandas as pd

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.grayordinates import Grayordinates
from AOTaccess.naming import fmt_run, fmt_sub

# File name endings in localizers/cifti, by their `desc` entity
_CIFTI_SUFFIXES = {
    "betas": "space-fsLR_den-170k_desc-betas_bold.dscalar.nii",
    "conditionmeans": "space-fsLR_den-170k_desc-conditionmeans_bold.dscalar.nii",
    "psc": "rec-nordicstc_run-{run}_space-fsLR_den-170k_desc-psc_bold.dtseries.nii",
    "medianpsc": "rec-nordicstc_space-fsLR_den-170k_desc-medianpsc_bold.dtseries.nii",
}


class LocalizerAccess:
    def __init__(self, root_dir=None, config=None):
        """Initialize a LocalizerAccess instance.

        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.localizers_dir = self.config.path("localizers")
        self._manifests = {}

    # ------------------------------------------------------------------
    # manifest
    # ------------------------------------------------------------------
    def manifest_path(self, localizer: str):
        """Path to a localizer's manifest.yaml."""
        return self.localizers_dir / localizer / "manifest.yaml"

    def _load_manifest(self, folder):
        """Parsed manifest.yaml of a folder, whatever localizer it names."""
        if folder not in self._manifests:
            with open(self.manifest_path(folder)) as f:
                self._manifests[folder] = yaml.safe_load(f)
        return self._manifests[folder]

    def manifest(self, localizer: str):
        """Parsed manifest.yaml for a localizer (lazy-loaded, cached).

        Raises DataNotFoundError when there is no such folder, and also when
        the folder holds the manifest of another localizer (a copy or backup).
        """
        path = self.manifest_path(localizer)
        if not path.exists():
            raise DataNotFoundError(
                f"Localizer manifest not found: {path}. "
                f"Known localizers: {self.localizers()}"
            )
        manifest = self._load_manifest(localizer)
        if manifest.get("localizer") != localizer:
            raise DataNotFoundError(
                f"'{localizer}' is not a localizer: {path} is the manifest of "
                f"'{manifest.get('localizer')}', so this folder is a copy of "
                f"another store. Known localizers: {self.localizers()}"
            )
        return manifest

    # ------------------------------------------------------------------
    # discovery
    # ------------------------------------------------------------------
    def localizers(self):
        """List localizers in the store.

        These are the subfolders whose manifest.yaml names the folder itself.
        """
        if not self.localizers_dir.exists():
            return []
        return sorted(
            p.name
            for p in self.localizers_dir.iterdir()
            if (p / "manifest.yaml").exists()
            and self._load_manifest(p.name).get("localizer") == p.name
        )

    def kind(self, localizer: str):
        """The localizer's output kind, e.g. 'parametric' or 'contrast'."""
        return self.manifest(localizer).get("kind")

    def description(self, localizer: str):
        """Free-text description of a localizer."""
        return self.manifest(localizer).get("description")

    def subjects(self, localizer: str):
        """List subjects available for a localizer."""
        return list(self.manifest(localizer).get("subjects", []))

    def models(self, localizer: str):
        """List fit models for a parametric localizer (empty if it has none)."""
        return list(self.manifest(localizer).get("models", {}))

    def maps(self, localizer: str, model: str = None):
        """List result-map names for a localizer.

        With ``model`` given, returns only maps that model produces (plus any
        model-independent maps).
        """
        all_maps = self.manifest(localizer).get("maps", {})
        if model is None:
            return sorted(all_maps)
        return sorted(
            m
            for m, info in all_maps.items()
            if not info.get("models") or model in info["models"]
        )

    def map_info(self, localizer: str, map: str):
        """Manifest metadata for one result map."""
        return self.manifest(localizer)["maps"][map]

    def conditions(self, localizer: str):
        """Condition names of a localizer with single trials, in manifest order.

        The 12 categories of ``floc`` or the 10 durations of ``time``; empty
        for ``prf``. This is the row order of ``read_betas(..., mean=True)``.
        """
        maps = self.manifest(localizer).get("maps", {})
        return [name for name, info in maps.items() if info.get("kind") == "betaseries"]

    def template_keys(self, localizer: str):
        """List path-template names defined in a localizer's manifest."""
        return list(self.manifest(localizer).get("path_templates", {}))

    # ------------------------------------------------------------------
    # path resolution
    # ------------------------------------------------------------------
    def resolve(self, localizer: str, template_key: str, **params):
        """Resolve a manifest path template to an absolute Path.

        Keyword arguments supply the template's ``{...}`` placeholders and are
        validated against the template's declared parameter list.
        """
        templates = self.manifest(localizer).get("path_templates", {})
        if template_key not in templates:
            raise KeyError(
                f"Localizer '{localizer}' has no path template '{template_key}'. "
                f"Available: {sorted(templates)}"
            )
        spec = templates[template_key]
        required = set(spec["parameters"])
        params = dict(params)
        if "sub" in params:
            params["sub"] = fmt_sub(params["sub"])
        missing = required - set(params)
        unexpected = set(params) - required
        if missing or unexpected:
            raise ValueError(
                f"Template '{template_key}' of localizer '{localizer}' expects "
                f"{sorted(required)}; missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}."
            )
        return self.localizers_dir / localizer / spec["template"].format(**params)

    def map_path(self, localizer: str, sub, map: str, **params):
        """Path to a localizer result map.

        Free parameters (model, resolution, ...) default to the manifest's
        ``defaults`` and may be overridden via keyword arguments. A name that
        this localizer does not know raises ValueError; one that it knows but
        this map does not have, such as ``model`` for a noise ceiling, has no
        effect.
        """
        manifest = self.manifest(localizer)
        templates = manifest.get("path_templates", {})
        known = set(manifest.get("defaults", {})).union(
            *(spec["parameters"] for spec in templates.values())
        ) - {"sub", "map"}
        unknown = sorted(set(params) - known)
        if unknown:
            raise ValueError(
                f"Localizer '{localizer}' has no parameter {unknown}. "
                f"Available: {sorted(known)}"
            )
        info = manifest.get("maps", {}).get(map)
        if info is None:
            raise ValueError(
                f"Localizer '{localizer}' has no map '{map}'. "
                f"Available: {self.maps(localizer)}"
            )
        merged = {**manifest.get("defaults", {}), **params}
        if info.get("models") and "model" in merged:
            if merged["model"] not in info["models"]:
                raise ValueError(
                    f"Map '{map}' of localizer '{localizer}' is not produced by "
                    f"model '{merged['model']}'; available: {info['models']}."
                )
        template_key = info.get("template", "default")
        spec = templates.get(template_key)
        if spec is None:
            raise KeyError(
                f"Map '{map}' of localizer '{localizer}' references unknown "
                f"path template '{template_key}'."
            )
        # Supply sub + map, then keep only what this template declares.
        candidate = {"sub": sub, "map": map, **merged}
        wanted = {k: v for k, v in candidate.items() if k in spec["parameters"]}
        return self.resolve(localizer, template_key, **wanted)

    def read_map(self, localizer: str, sub, map: str, **params):
        """Read a localizer result map as an ndarray."""
        path = self.map_path(localizer, sub, map, **params)
        if not path.exists():
            raise DataNotFoundError(
                f"Localizer map not found: {path}\n"
                f"(localizer={localizer}, sub={sub}, map={map}, params={params})"
            )
        return np.asarray(nib.load(path).get_fdata())

    # ------------------------------------------------------------------
    # single trials and time courses
    # ------------------------------------------------------------------
    def cifti_path(self, localizer: str, sub, desc: str, run: int = None):
        """Path to one of the localizer's 170k CIFTI files.

        Parameters:
            desc: ``"betas"`` or ``"conditionmeans"`` (floc, time),
                ``"psc"`` (one pRF run, needs ``run``) or ``"medianpsc"``
                (the median over the pRF runs).
        """
        if desc not in _CIFTI_SUFFIXES:
            raise ValueError(f"desc must be one of {sorted(_CIFTI_SUFFIXES)}, got {desc!r}")
        if (desc == "psc") != (run is not None):
            raise ValueError("Give a run number for desc='psc', and only there")
        manifest = self.manifest(localizer)
        session = manifest["session"]
        # The pRF manifest names no task; its session is named after the task.
        task = manifest.get("task", session[len("ses-"):])
        sub = f"sub-{fmt_sub(sub)}"
        suffix = _CIFTI_SUFFIXES[desc]
        if run is not None:
            suffix = suffix.format(run=fmt_run(run))
        return (
            self.localizers_dir / "cifti" / sub / session / "func"
            / f"{sub}_{session}_task-{task}_{suffix}"
        )

    @staticmethod
    def _load_image(path):
        if not path.exists():
            raise DataNotFoundError(f"Localizer file not found: {path}")
        return nib.load(path)

    def _read_cifti(self, path, structure, hemi):
        """``(row axis, rows x selected grayordinates)`` of a CIFTI file.

        The files are uncompressed: only the selected part is read from disk.
        """
        img = self._load_image(path)
        selected = Grayordinates(img.header.get_axis(1)).select(structure, hemi)
        return img.header.get_axis(0), np.asanyarray(img.dataobj)[:, selected]

    def read_trials(self, localizer: str, sub):
        """The localizer's single trials, one row per trial in session order.

        Row *i* is row *i* of :meth:`read_betas` in either space. The columns
        are those of the localizer's ``design/*_trials.tsv`` plus, in front,
        ``map_index`` (the row number, which is the map's place in the CIFTI
        beta file). The most useful ones:

        * ``category``, ``domain``, ``clip``, ``rep`` (floc) or ``label``,
          ``duration_ms``, ``frames``, ``run`` (time): what was shown;
        * ``session_trial``: place among the 660 trials of ``ses-fLocDur``, in
          which the two localizers alternated;
        * ``series_volume``: place among the 30 trials of its condition, which
          is the volume in ``read_map("floc", sub, category)`` or
          ``read_map("time", sub, label)``.

        The ``condition`` column is something else: the part of the file name
        that :meth:`GLMSingleAccess.read_condition_betas` takes.

        Raises ValueError for ``prf``, which has no trials.
        """
        if "trials" not in self.template_keys(localizer):
            raise ValueError(
                f"Localizer '{localizer}' has no single trials. Its responses are "
                f"time courses: use read_timeseries('{localizer}', sub)."
            )
        path = self.resolve(localizer, "trials", sub=sub)
        if not path.exists():
            raise DataNotFoundError(f"Localizer trial table not found: {path}")
        trials = pd.read_csv(path, sep="\t")
        trials.insert(0, "map_index", np.arange(len(trials)))
        return trials

    def read_betas(self, localizer: str, sub, space="fsLR", mean=False,
                   structure=None, hemi=None, resolution=None):
        """Single-trial responses of ``floc`` or ``time``, or their condition means.

        Values are GLMsingle betas in percent signal change against the blank
        baseline, as float32, neither z-scored nor thresholded. They differ
        from ``GLMSingleAccess.read_condition_betas``: those are z-scored per
        voxel over all 660 trials of the session, fLoc and duration mapper
        together, so 0 there is the session mean and not the baseline, and
        its fLoc files hold one clip (2 trials) instead of one category (30).

        0.1 to 0.2 % of the voxels hold impossible betas (above 100 %) from
        failed GLMsingle fits. They are passed on as stored and also enter the
        means: use medians or leave such locations out.

        Parameters:
            space: ``"fsLR"`` for the 170k CIFTI files (170,494 grayordinates,
                sampled from the 1.25 mm volumes) or ``"T1w"`` for volumes.
            mean: Return the mean over the 30 trials of each condition.
            structure, hemi: Which grayordinates, as in
                :meth:`Grayordinates.select`; ``fsLR`` only. Nothing else is
                read from disk.
            resolution: ``"2p0mm"`` (default) or ``"1p25mm"``; ``T1w`` only.

        Returns:
            ``fsLR``: ``(rows, grayordinates)``; NaN is missing data and zero
            is data.
            ``T1w``: ``(rows, X, Y, Z)``, so ``betas[:, roi_mask]`` is
            ``(rows, voxels)``. **Voxels outside the analysed mask are 0**, not
            NaN; the mask is the manifest's ``mask`` path template. All trials
            take about 0.7 GB of memory at 2 mm and 3 GB at 1.25 mm; one
            condition alone is ``read_map(localizer, sub, name)``, with a name
            from :meth:`conditions`.

            The rows are those of :meth:`read_trials`, or with ``mean=True``
            the names in :meth:`conditions`.
        """
        trials = self.read_trials(localizer, sub)
        if space == "fsLR":
            if resolution is not None:
                raise ValueError("resolution applies to space='T1w' only")
            return self._read_cifti_betas(localizer, sub, trials, mean, structure, hemi)
        if space == "T1w":
            if structure is not None or hemi is not None:
                raise ValueError("structure and hemi apply to space='fsLR' only")
            return self._read_volume_betas(localizer, sub, trials, mean, resolution)
        raise ValueError(f"space must be 'fsLR' or 'T1w', got {space!r}")

    def _read_cifti_betas(self, localizer, sub, trials, mean, structure, hemi):
        path = self.cifti_path(localizer, sub, "conditionmeans" if mean else "betas")
        maps, betas = self._read_cifti(path, structure, hemi)
        # The row labels come from another file, so check them by name.
        if mean:
            matches = list(maps.name) == self.conditions(localizer)
        else:
            matches = [name.split("_")[0] for name in maps.name] == [
                f"trial-{t:03d}" for t in trials["session_trial"]
            ]
        if not matches:
            raise ValueError(
                f"The maps of {path} do not match the "
                f"{'conditions' if mean else 'trial table'} of localizer '{localizer}'"
            )
        return betas

    def _read_volume_betas(self, localizer, sub, trials, mean, resolution):
        params = {"space": "T1w"}
        if resolution is not None:
            params["resolution"] = resolution
        conditions = self.conditions(localizer)
        shown = next(
            trials[column] for column in trials if set(trials[column]) == set(conditions)
        )
        out = None
        for i, condition in enumerate(conditions):
            img = self._load_image(self.map_path(localizer, sub, condition, **params))
            series = np.moveaxis(np.asarray(img.dataobj, dtype=np.float32), -1, 0)
            if out is None:
                n_rows = len(conditions) if mean else len(trials)
                out = np.empty((n_rows,) + series.shape[1:], dtype=np.float32)
            if mean:
                out[i] = series.mean(axis=0, dtype=np.float64)
            else:
                rows = np.flatnonzero(shown == condition)
                out[rows] = series[trials["series_volume"].to_numpy()[rows]]
        return out

    def read_timeseries(self, localizer: str, sub, run: int = None,
                        structure=None, hemi=None):
        """pRF time courses in the 170k HCP space, with their time axis.

        **The baseline is 100, not 0**, and the values are returned as stored:
        percent of the location's own mean signal over the run, shifted so
        that the blank screen at the start of the run is close to 100. A value
        of 101 is one percent above baseline; subtract 100 to get percent
        signal change. Slow drifts were removed.

        Parameters:
            run: Run number (1 to 10). ``None`` reads the median over the ten
                runs, taken volume by volume, to which the pRF models were
                fitted (``read_map("prf", sub, "medianpsc")`` is its volume).
            structure, hemi: Which grayordinates, as in
                :meth:`Grayordinates.select`.

        Returns:
            (ndarray, ndarray): ``(340 volumes, grayordinates)`` as float32 and
            the time of each volume in seconds from the start of the run
            (0, 0.9, 1.8, ...).

            NaN is missing data. The median is missing wherever any of the ten
            runs is, although the stored pRF fits do have values there; this
            matters most in the brain stem and cerebellum of sub-005.
        """
        if "trials" in self.template_keys(localizer):
            raise ValueError(
                f"Localizer '{localizer}' has single trials and no time courses: "
                f"use read_betas('{localizer}', sub)."
            )
        path = self.cifti_path(localizer, sub, "medianpsc" if run is None else "psc", run)
        volumes, data = self._read_cifti(path, structure, hemi)
        return data, volumes.time

    def reliability_null(self, localizer: str, sub, resolution="2p0mm"):
        """Chance level of the duration mapper's ``durationCurveReliability`` map.

        The same split-half correlation after shuffling the duration labels,
        pooled over the analysed voxels of this subject and voxel size.

        Returns:
            dict: ``mean``, ``p50``, ``p95`` and ``p99`` (Pearson r). Voxels
            above ``p95`` respond more consistently to duration than 95 % of
            voxels do by chance.
        """
        if "reliability_sidecar" not in self.template_keys(localizer):
            raise ValueError(f"Localizer '{localizer}' has no reliability map")
        path = self.resolve(
            localizer, "reliability_sidecar", sub=sub, space="T1w", resolution=resolution
        )
        if not path.exists():
            raise DataNotFoundError(f"Localizer reliability sidecar not found: {path}")
        with open(path) as f:
            sidecar = json.load(f)
        return {
            name: float(sidecar[f"curve_split_half_null_{name}"])
            for name in ("mean", "p50", "p95", "p99")
        }
