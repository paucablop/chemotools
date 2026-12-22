API Reference
=============

The public Python API for ``chemotools``. This section provides a technical reference for all importable modules and classes.

For detailed documentation with examples and visual guides, see the :doc:`Methods </methods/index>` section.

.. toctree::
   :maxdepth: 1
   :caption: Core Modules

   Augmentation <augmentation>
   Baseline <baseline>
   Derivative <derivative>
   Feature Selection <feature_selection>
   Outliers <outliers>
   Scale <scale>
   Scatter <scatter>
   Smooth <smooth>
   Utilities <utils>

.. toctree::
   :maxdepth: 1
   :caption: Spectroscopy & Adaptation

   Physics <physics>
   Adaptation <adaptation>

.. toctree::
   :maxdepth: 1
   :caption: Visualization & Inspection

   Plotting <plotting>
   Inspector <inspector>

.. toctree::
   :maxdepth: 1
   :caption: Classification

   Classification <classification>

Quick Import Reference
----------------------

All classes can be imported directly from their respective modules:

.. code-block:: python

   from chemotools.baseline import AirPls, ArPls
   from chemotools.augmentation import AddNoise, BaselineShift
   from chemotools.scale import MinMaxScaler, NormScaler
   from chemotools.outliers import HotellingT2, Leverage
   from chemotools.physics import IntensityConversion
   from chemotools.adaptation import DirectStandardization, PiecewiseDirectStandardization, XAxisInterpolator
   from chemotools.plotting import SpectraPlot, ScoresPlot
   from chemotools.inspector import PCAInspector, PLSRegressionInspector
   from chemotools.classification import PLSDiscriminantAnalysis
   # ... and so on