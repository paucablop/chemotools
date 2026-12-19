chemotools.classification
=========================

.. currentmodule:: chemotools.classification

Assign class labels or test whether a spectrum belongs to one or more reference classes.

**Import from this module:**

.. code-block:: python

   from chemotools.classification import (
       OneClassPCA,
       PLSDiscriminantAnalysis,
       SIMCA,
   )

Available Classes
-----------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Class
     - Description
   * - :doc:`OneClassPCA </methods/generated/chemotools.classification.OneClassPCA>`
     - Test membership in a single reference class using PCA.
   * - :doc:`PLSDiscriminantAnalysis </methods/generated/chemotools.classification.PLSDiscriminantAnalysis>`
     - Partial Least Squares Discriminant Analysis for classification
   * - :doc:`SIMCA </methods/generated/chemotools.classification.SIMCA>`
     - Fit an independent detector per class. A spectrum can match multiple classes or none.

See Also
--------

:doc:`Classification Methods Overview </methods/classification>` - Complete documentation for the classification module

:doc:`Coffee classification </learn/pls_classification>` - Worked example using ATR-MIR spectra