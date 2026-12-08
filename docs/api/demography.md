# Population histories

Prepare a [population history](#drifft.Demography) once and bind it to a frequency map with [`DemographicTransition`](#drifft.DemographicTransition). Use its equilibrium methods to initialize at the oldest size before advancing through the history.

::: drifft.Demography
    options:
        members: [__init__, prepare]

---

::: drifft.DemographicGeometry
    options:
        members: [__getitem__, __iter__, __len__]

---

::: drifft.DemographicTransition
    options:
        members: [__init__, equilibrium_distribution, equilibrium_spectrum, advance, expect]

---

::: drifft.DemographicResult
    options:
        members: []

---

::: drifft.IntervalDiagnostics
    options:
        members: []

---

::: drifft.DemographicExpectation
    options:
        members: []
