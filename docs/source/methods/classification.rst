Classification
==============
Assign samples to discrete classes from their spectra with PLS Discriminant
Analysis, which builds on the same fast, exact Improved Kernel PLS solver used
for regression.

For material identification, a spectrum may match more than one reference
material or fall outside the reference library. Use
:doc:`OneClassPCA <generated/chemotools.classification.OneClassPCA>` to test
membership in one reference class, or
:doc:`SIMCA <generated/chemotools.classification.SIMCA>` to test each class
independently. SIMCA can use the same detector configuration for all classes
or a different detector for each class.

.. toctree::
    :maxdepth: 3
    :caption: API Modules

    classification_methods
