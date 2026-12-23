=========
Changelog
=========

Version 0.1.0
-------------

First public release.

Features
''''''''

- Mesocyclone detection from dealiased Doppler velocity sweeps of one or more radars,
  following the algorithm of Feldmann et al. (2021), through the single entry point
  ``polarwind.meso.mesocyclone.detect_mesocyclones``.
- Processing restricted to thunderstorm cells given as polygons, which are rasterised and
  mapped onto each radar sweep.
- Velocity preprocessing (smoothing) and azimuthal-shear calculation, with correction of
  residual dealiasing errors.
- Pattern-vector identification and grouping into cyclonic and anticyclonic shear groups,
  filtered by range-dependent rotational-velocity, vorticity and size thresholds. An
  additional PCA axis-ratio criterion can be enabled with ``pca_criterion`` (off by default).
  Shear groups spanning fewer than ``range_length_min_px`` range bins (3 by default) are
  discarded.
- Extraction of mesocyclone objects from the shear groups of all radars and elevations,
  with vertical-depth and second-radar confirmation criteria.
- Pydantic configuration models for the radar network, scan strategy, cells and detection
  settings, loadable from YAML. Unknown or misspelled settings raise a validation error
  instead of being silently ignored.
- JSON export of the detected mesocyclones, and a parser that reads them back into a
  pandas DataFrame. The individual shear groups of each mesocyclone are written only on
  request, with ``output_settings.include_shear_groups`` (off by default), and parsed back
  into one row per shear group with ``include_shear_groups=True``.
- Toy example running the full detection on synthetic data
  (``examples/toy_detect_mesocyclones.py``), a template for real data that reads one sweep file
  at a time (``examples/real_data_detect_mesocyclones.py``), and example YAML configurations
  for the toy and the MeteoSwiss radar networks and for the mesocyclone settings
  (``examples/config``).
