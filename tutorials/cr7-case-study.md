# CR7: A Lyman Break Galaxy Case Study

## Introduction

Welcome to this practical case study on identifying a Lyman Break Galaxy (LBG) using the famous **CR7** as an example. CR7 (COSMOS Redshift 7) is one of the brightest Lyman‑α emitters known at redshift z ≈ 6.6, discovered via the Lyman‑break technique. This tutorial walks you through the core concepts and steps that professional astronomers use to find such distant galaxies in deep‑field surveys.

## What is the Lyman Break?

The Lyman break is a sharp drop in a galaxy’s spectral energy distribution (SED) at wavelengths shorter than the Lyman limit (912 Å in the rest frame). When a galaxy is at high redshift, this break is shifted into the optical or near‑infrared, causing the galaxy to “drop out” of filters blueward of the break. By comparing fluxes in adjacent broadband filters, we can select candidate high‑redshift galaxies without needing a full spectrum.

### How the Technique Works

1. **Filter Imaging**: Obtain deep images in several broadband filters (e.g., *u*, *g*, *r*, *i*, *z* for ground‑based surveys).
2. **Color Selection**: Define a color‑color region where high‑redshift galaxies are expected to lie (e.g., *g*‑*r* > 1.5 and *r*‑*i* < 0.5 for a z ∼ 6 dropout).
3. **Dropout Identification**: Objects that are detected in redder bands but undetected (or very faint) in bluer bands are candidate LBGs.
4. **Follow‑up**: Confirm candidates with spectroscopy or deeper imaging.

## CR7’s Discovery

CR7 was identified in the COSMOS field as a *z*‑band dropout (missing in *i*‑band and bluer filters) with an exceptionally strong Lyman‑α emission line. Its rest‑frame ultraviolet luminosity is several times higher than typical galaxies at the same redshift, making it a prime example of a luminous LBG.

## Using This Tutorial

The companion Python script `cr7_ds9_visualizer.py` illustrates how to:

- Load simulated photometry for a high‑redshift candidate.
- Plot its SED and highlight the Lyman break.
- Generate a three‑panel image showing the “dropout” in different filters, mimicking what you would see in SAOImage DS9.

Run the script and modify the input parameters to experiment with different selection criteria.

## Next Steps

After mastering this case study, try applying the same color‑cut methods to public deep‑field catalogs (e.g., COSMOS, CANDELS, HST Frontier Fields). With practice, you could discover your own high‑redshift candidates!

## Further Reading

- Sobral et al. (2015) – The discovery paper of CR7.
- Steidel et al. (1996) – The classic paper on LBG selection.
- [SAOImage DS9](https://sites.google.com/cfa.harvard.edu/saoimageds9) – A powerful image‑display tool used by astronomers worldwide.

---

*Happy galaxy hunting!*