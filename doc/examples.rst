Examples
================================================

Toy mesocyclone detection
-------------------------

This self-contained script runs the full mesocyclone detection on synthetic data, so no
radar data is needed. Two radars observe a cyclonic rotation embedded in a uniform
environmental wind, and two thunderstorm cells are given: one containing the rotation, one
containing only the environmental wind. The expected result is a single cyclonic
mesocyclone in the first cell, seen by both radars.

It shows how to build the inputs that :func:`polarwind.meso.mesocyclone.detect_mesocyclones`
expects (a :class:`~polarwind.config.radar.RadarConfig`, an iterator of
:class:`~polarwind.data.sweep.SweepDataInput` sweeps and a list of
:class:`~polarwind.config.cell.CellPolygon` cells), and is a starting point for your own
pipeline: replace ``synthetic_sweeps`` with a reader for your radar data and
``circular_cell`` with your cell polygons.

With ``polarwind`` installed, copy the script below and run it::

    python toy_detect_mesocyclones.py > mesocyclones.json

The detected mesocyclones are logged to stderr and printed to stdout as JSON.

.. literalinclude:: ../examples/toy_detect_mesocyclones.py
   :language: python

Configuration files
-------------------

Instead of building the configuration in Python, it can be kept in YAML files and loaded
with :func:`~polarwind.config.utils.load_radar_config` and
:func:`~polarwind.config.utils.load_meso_config`:

.. code-block:: python

    from polarwind.config.utils import load_meso_config, load_radar_config

    radar_config = load_radar_config("radar_toy.yaml")
    meso_config = load_meso_config("meso.yaml")

The available settings, with their defaults and units, are described on the
:doc:`config/index` pages.

Toy radar network
'''''''''''''''''

The radar network and scan strategy of the toy example above, as a YAML file. In a radar
configuration, ``polar_resolution`` is applied to every elevation that does not define its own
``resolution``.

.. literalinclude:: ../examples/config/radar_toy.yaml
   :language: yaml

MeteoSwiss radar network
''''''''''''''''''''''''

A realistic configuration: the five radars of the Swiss operational network, with Swiss
coordinates (LV03) and the 20-elevation scan strategy.

.. literalinclude:: ../examples/config/radar_meteoswiss.yaml
   :language: yaml

Mesocyclone settings
''''''''''''''''''''

Only the settings that differ from the defaults need to be given; all others keep their
default values. The toy example uses the defaults, so it needs no mesocyclone file.

.. literalinclude:: ../examples/config/meso.yaml
   :language: yaml
