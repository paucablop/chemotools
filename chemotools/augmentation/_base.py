"""
The :mod:`chemotools.augmentation._base` module implements shared helpers for
the augmentation transformers.
"""

# License: MIT


class _RandomStateMixin:
    """Load augmenters pickled when the random generator was the private ``_rng``.

    The fitted generator is now the public ``rng_`` attribute. Must come before
    ``BaseEstimator`` in the bases, so this ``__setstate__`` runs.
    """

    def __setstate__(self, state: dict) -> None:
        """Restore state while keeping backward compatibility with old pickles."""
        super().__setstate__(state)  # type: ignore[ty:unresolved-attribute]  # BaseEstimator, later in the MRO
        if "_rng" in self.__dict__ and "rng_" not in self.__dict__:
            self.rng_ = self.__dict__.pop("_rng")
