API reference
=============

Every public module of ``AOTaccess``. The pages are made from the docstrings in
the source. Start with :mod:`~AOTaccess.subject`; the other modules are for what
it does not cover.

.. currentmodule:: AOTaccess

Main entry points
-----------------

.. autosummary::
   :toctree: _autosummary
   :recursive:

   subject
   group
   discovery
   aot_access

Responses
---------

.. autosummary::
   :toctree: _autosummary
   :recursive:

   glmsingle_access
   cifti_access
   surface_beta_access
   grayordinates
   preproced_access
   bids_access

Regions, localizers and anatomy
-------------------------------

.. autosummary::
   :toctree: _autosummary
   :recursive:

   brain
   roi_access
   localizer_access
   prf_access
   anatomy_access
   freesurfer_access
   pycortex_access

Trials, behaviour and stimuli
-----------------------------

.. autosummary::
   :toctree: _autosummary
   :recursive:

   trial_data
   expdesign_access
   eyetracking_access
   physio_access
   memoryscore_access
   stimulus_info_access
   explog_access

Configuration
-------------

.. autosummary::
   :toctree: _autosummary
   :recursive:

   config
   naming
   errors

Checking the dataset
--------------------

For maintainers; see :doc:`../reference/maintenance`.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   coverage
   release
   release.rules
   release.audit
   release.cli
