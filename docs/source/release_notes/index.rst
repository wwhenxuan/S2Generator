Release notes
=============

Highlights for recent tags. Older tags are on the GitHub
`Releases <https://github.com/wwhenxuan/S2Generator/releases>`_ page.

0.1.0
-----

First stable release. The generators are the same as in 0.0.23;
this version is the one to cite and the one the public documentation
is built from.

* Documentation site: cover image, acknowledgement figure, and a
  working API contents page. :class:`~s2generator.simulator.IQSimulator`
  and :class:`~s2generator.simulator.LowPassFilter` section headings
  no longer collide.
* Gallery cards show ``S²`` instead of raw ``S^2``, and long titles
  stay inside the card. SCM example figures are loaded from the
  repository instead of a missing ``master`` branch URL.
* The ARIMA gallery example uses a fixed seed and does not abort the
  docs build when residuals fail the white-noise check.
* Docstrings for the Wiener filter, Yule–Walker solver, ARIMA ACF,
  and ``time_series_mixup`` render as valid reStructuredText.

0.0.23
------

* ``s2generator.utils`` was reorganised, with matching unit tests.
* Forecastability tools: ForeCA, slow feature analysis, spectral
  entropy, and omega.
* Gallery sources are Python scripts executed by Sphinx-Gallery.

0.0.22
------

* ``IQSimulator``: real series (or ARMA) → complex IQ with a fitted
  two-sided / analytic DeepMIMO Doppler spectrum.
* Packaged ``city_37_seoul_3p5`` CSI subset and ``load_deepmimo_iq``.
* Documentation rebuilt on the PyData Sphinx theme with Sphinx-Gallery
  examples.

0.0.21
------

* ``HammersteinWienerSimulator``: a Wiener filter with static
  input and output maps, plus a gallery example.
* Intrinsic-mode-function coupling fix.
* ARIMA simulator random-state handling fix.

Earlier
-------

Tags from 0.0.2 through 0.0.20 are on GitHub Releases, including the
NeurIPS 2025 series–symbol paper announcement.
