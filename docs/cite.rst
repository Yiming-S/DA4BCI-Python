.. meta::
   :description: How to cite the DA4BCI Python package. Reference, BibTeX entry and DOI for all versions, and where to find the version that you used.

Cite DA4BCI
===========

If you used the package, cite the archived release and give the version.

  Shen, Y., & Degras, D. (2026). *DA4BCI-Python* (version |release|) [Computer software]. Zenodo.
  https://doi.org/10.5281/zenodo.25343489

.. code-block:: bibtex

   @software{da4bci_python,
     author    = {Shen, Yiming and Degras, David},
     title     = {{DA4BCI-Python}},
     year      = {2026},
     version   = {0.4.0},
     publisher = {Zenodo},
     doi       = {10.5281/zenodo.25343489},
     url       = {https://doi.org/10.5281/zenodo.25343489}
   }

This DOI covers all versions. `Zenodo <https://doi.org/10.5281/zenodo.25343489>`__ also lists one DOI per version.

Please also cite the paper of the method that you used. Each method page gives it at the end.

Your version
------------

.. example::

   import da4bci
   print(da4bci.__version__)

To install the same version again, name it, for example ``python -m pip install da4bci==0.4.0``. Results can change
between versions. The `list of changes <https://github.com/Yiming-S/DA4BCI-Python/blob/main/CHANGELOG.md>`__ says which.
