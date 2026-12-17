.. image:: https://img.shields.io/pypi/v/polarwind.svg
    :target: https://pypi.org/project/polarwind/

.. image:: https://img.shields.io/pypi/pyversions/polarwind.svg
    :target: https://pypi.org/project/polarwind/

.. image:: https://img.shields.io/pypi/l/polarwind.svg
    :target: https://pypi.org/project/polarwind/

.. image:: https://github.com/MeteoSwiss/polarwind/actions/workflows/github-code-scanning/codeql/badge.svg
    :target: https://github.com/MeteoSwiss/polarwind/actions/workflows/github-code-scanning/codeql

.. image:: https://github.com/MeteoSwiss/polarwind/actions/workflows/CI_test.yaml/badge.svg
    :target: https://github.com/MeteoSwiss/polarwind/actions/workflows/CI_test.yaml

.. image:: https://github.com/MeteoSwiss/polarwind/actions/workflows/CI_publish_dev_documentation.yaml/badge.svg
    :target: https://github.com/MeteoSwiss/polarwind/actions/workflows/CI_publish_dev_documentation.yaml

===============
Getting Started
===============

Polarwind is a Python package for mesocyclone detection, building on the research presented by Feldmann et al. (2021).

Reference

Feldmann, M., Germann, U., Gabella, M., and Berne, A. (2021). A characterisation of Alpine mesocyclone occurrence. Weather and Climate Dynamics, 2, 1225–1244. https://doi.org/10.5194/wcd-2-1225-2021.



Development Setup with Poetry
-----------------------------

Building the Project
''''''''''''''''''''
.. code-block:: console

    $ cd polarwind
    $ poetry install

Run Tests
'''''''''

.. code-block:: console

    $ poetry run pytest

Run Quality Tools
'''''''''''''''''

.. code-block:: console

    $ poetry run pylint polarwind
    $ poetry run mypy polarwind

Generate Documentation
''''''''''''''''''''''

.. code-block:: console

    $ poetry run sphinx-build doc doc/_build

Then open the index.html file generated in *polarwind/doc/_build/*.

Build wheels
''''''''''''

.. code-block:: console

    $ poetry build

Using the Library
-----------------

To install polarwind in your project, run this command in your terminal:

.. code-block:: console

    $ poetry add polarwind

You can then use the library in your project through

    import polarwind

For a complete, self-contained example that runs the mesocyclone detection on synthetic data,
see `examples/toy_detect_mesocyclones.py <https://github.com/MeteoSwiss/polarwind/blob/main/examples/toy_detect_mesocyclones.py>`__.
It is also shown, with an explanation, on the Examples page of the documentation.

Release the Project
-------------------

The project follows the **GitOps concept**: releases are triggered whenever a Git TAG is created.

The TAG must follow the `semantic version <https://semver.org/>`__ format and `PEP 440 <https://peps.python.org/pep-0440/>`__ , otherwise the release task will fail.

Follow these steps to create a new release:

* Adapt CHANGELOG.rst with release information
* Adapt ``doc/_static/switcher_config.json`` adding the new documentation URL for the release
* Create a new Release in the Github project
