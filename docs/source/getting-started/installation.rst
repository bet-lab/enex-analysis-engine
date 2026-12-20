Installation
=============

Installing the Package
----------------------

The package requires Python 3.12 or later.

The package vendors the TMHP heat-pump library as a git submodule at
``src/enex_analysis/tmhp``. Clone with submodules, or initialize them in an
existing checkout, before installing:

.. code-block:: bash

   git clone --recurse-submodules https://github.com/bet-lab/enex-analysis-engine.git
   cd enex-analysis-engine
   uv sync

.. code-block:: bash

   git submodule update --init --recursive   # in an existing checkout

Installing the package in another project with uv:

.. code-block:: bash

   uv add git+https://github.com/bet-lab/enex-analysis-engine.git

Importing ``enex_analysis`` loads the vendored TMHP package as
``enex_analysis.tmhp`` and makes ``tmhp`` an alias of it; the vendored source is
not added to ``sys.path``. ``tmhp.X`` and ``enex_analysis.tmhp.X`` are the same
module objects, so classes from either name pass ``isinstance`` checks against
each other, and pickled classes (for example, ones sent to a ``spawn`` process
pool) are restored wherever ``enex_analysis`` is importable. Import
``enex_analysis`` before using the name ``tmhp``. If a different ``tmhp`` is
already imported, ``enex_analysis`` leaves it in place, keeps its own copy, and
emits a ``RuntimeWarning``: classes of the two copies are then distinct.

Dependencies
------------

Core dependencies (installed by default):

* `CoolProp <https://pypi.org/project/CoolProp/>`_ (>=8.1.0)
* `dartwork-mpl <https://pypi.org/project/dartwork-mpl/>`_ (>=0.7.1, <0.8)
* `matplotlib <https://pypi.org/project/matplotlib/>`_ (>=3.11.2)
* `numpy <https://pypi.org/project/numpy/>`_ (>=2.3.5)
* `pandas <https://pypi.org/project/pandas/>`_ (>=3.1.0)
* `pvlib <https://pypi.org/project/pvlib/>`_ (>=0.16.2)
* `pygfunction <https://pypi.org/project/pygfunction/>`_ (>=2.3.1)
* `python-dateutil <https://pypi.org/project/python-dateutil/>`_ (>=2.9.0), used to check that a ``start_time`` string gives its whole date
* `requests <https://pypi.org/project/requests/>`_ (>=2.32.2), used by the weather and water-temperature loaders
* `scipy <https://pypi.org/project/scipy/>`_ (>=1.15.2)
* `tqdm <https://pypi.org/project/tqdm/>`_ (>=4.67.1)

Optional extras
^^^^^^^^^^^^^^^

Install an extra with ``uv sync --extra <name>`` (or
``pip install "enex-analysis-engine[<name>]"``):

.. list-table::
   :header-rows: 1
   :widths: 15 55 30

   * - Extra
     - Adds
     - Needed for
   * - ``notebook``
     - ``notebook``, ``ipykernel``
     - running the example notebooks
   * - ``api``
     - ``fastapi``, ``pydantic``, ``uvicorn``
     - ``enex_analysis.api.fastapi_main`` and ``enex_analysis.api.routers.ashpb_router`` (the HTTP service)
   * - ``study``
     - ``SALib``, ``opencv-python``, ``xlrd``, ``openpyxl``
     - sensitivity studies, image and spreadsheet scripts
   * - ``dev``
     - pytest, hypothesis, ruff, mypy, plus the API libraries
     - running the test suite
   * - ``docs``
     - Sphinx and theme packages, plus the API libraries
     - building this documentation

The packages ``enex_analysis.api`` and ``enex_analysis.api.routers`` import in a
default installation. The modules that build the service,
``enex_analysis.api.fastapi_main`` and ``enex_analysis.api.routers.ashpb_router``,
need the ``api`` extra; without it, importing them fails with
``ModuleNotFoundError: No module named 'fastapi'``.
