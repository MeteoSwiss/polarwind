.. image:: https://img.shields.io/pypi/v/m-dating.svg
    :target: https://pypi.org/project/m-dating/

.. image:: https://img.shields.io/pypi/pyversions/m-dating.svg
    :target: https://pypi.org/project/m-dating/

.. image:: https://img.shields.io/pypi/l/m-dating.svg
    :target: https://pypi.org/project/m-dating/

.. image:: https://github.com/MeteoSwiss/m-dating/actions/workflows/github-code-scanning/codeql/badge.svg
    :target: https://github.com/MeteoSwiss/m-dating/actions/workflows/github-code-scanning/codeql

.. image:: https://github.com/MeteoSwiss/m-dating/actions/workflows/CI_test.yaml/badge.svg
    :target: https://github.com/MeteoSwiss/m-dating/actions/workflows/CI_test.yaml

.. image:: https://github.com/MeteoSwiss/m-dating/actions/workflows/CI_publish_dev_documentation.yaml/badge.svg
    :target: https://github.com/MeteoSwiss/m-dating/actions/workflows/CI_publish_dev_documentation.yaml

===============
Getting Started
===============

Library for mesocyclone detection and tracking based on the algorithm developed by Monika Feldmann.




Development Setup with Poetry
-----------------------------

Building the Project
''''''''''''''''''''
.. code-block:: console

    $ cd m-dating
    $ poetry install

Run Tests
'''''''''

.. code-block:: console

    $ poetry run pytest

Run Quality Tools
'''''''''''''''''

.. code-block:: console

    $ poetry run pylint m_dating
    $ poetry run mypy m_dating

Generate Documentation
''''''''''''''''''''''

.. code-block:: console

    $ poetry run sphinx-build doc doc/_build

Then open the index.html file generated in *m-dating/doc/_build/*.

Build wheels
''''''''''''

.. code-block:: console

    $ poetry build

Using the Library
-----------------

To install m-dating in your project, run this command in your terminal:

.. code-block:: console

    $ poetry add m-dating

You can then use the library in your project through

    import m_dating

Release the Project
-------------------

The project follows the **GitOps concept**: releases are triggered whenever a Git TAG is created.

The TAG must follow the `semantic version <https://semver.org/>`__ format and `PEP 440 <https://peps.python.org/pep-0440/>`__ , otherwise the release task will fail.

Follow these steps to create a new release:

* Adapt CHANGELOG.rst with release information
* Adapt ``doc/_static/switcher_config.json`` adding the new documentation URL for the release
* Create a new Release in the Github project
