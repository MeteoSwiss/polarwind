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
