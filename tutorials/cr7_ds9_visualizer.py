#!/usr/bin/env python3
"""
CR7 DS9‑Style Visualizer
========================

A simple script to illustrate the Lyman‑break “dropout” nature of a high‑redshift
galaxy candidate, mimicking the workflow of SAOImage DS9 users.

Purpose:
--------
- Load simulated photometry for a candidate like CR7.
- Plot the spectral energy distribution (SED) and mark the Lyman break.
- Generate a three‑panel figure showing the candidate in three different filters
  (e.g., i‑band, z‑band, Y‑band) to visualize the dropout.

Usage:
------
Run the script as-is to see the example with dummy data. You can replace the
dummy data with your own catalog values.

Dependencies:
-------------
- numpy
- matplotlib
- astropy (optional, for real catalog access)

Author: Your Name (professional distant galaxy hunter)
Date:   December 2025
"""

import numpy as np
import matplotlib.pyplot as plt

def simulate_photometry():
    """
    Return dummy photometry for a z ≈ 6.6 Lyman‑break galaxy.

    Returns
    -------
    filters : list of str
        Filter names.
    wavelengths : ndarray
        Effective wavelengths in Angstrom.
    fluxes : ndarray
        Flux densities in arbitrary units.
    errors : ndarray
        1‑sigma uncertainties.
    """
    filters = ['u', 'g', 'r', 'i', 'z', 'Y', 'J']
    wavelengths = np.array([3500., 4800., 6250., 7700., 9100., 10200., 12500.])
    # Simulate a strong dropout blueward of z‑band (i‑band and bluer are faint)
    fluxes = np.array([0.01, 0.02, 0.05, 0.1, 2.0, 1.8, 1.6])
    errors = 0.1 * fluxes
    return filters, wavelengths, fluxes, errors

def plot_sed(filters, wavelengths, fluxes, errors):
    """
    Plot the SED with the Lyman break highlighted.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(wavelengths, fluxes, yerr=errors, fmt='o', capsize=5,
                label='Measured flux')
    ax.axvline(912. * (1 + 6.6), color='red', linestyle='--',
               label='Lyman limit (z=6.6)')
    ax.set_xlabel('Wavelength (Å)')
    ax.set_ylabel('Relative Flux')
    ax.set_title('SED of a CR7‑like Lyman‑Break Galaxy')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.7)
    return fig

def plot_dropout_images():
    """
    Create a three‑panel image showing the candidate in i, z, Y filters.
    This is a placeholder; real scripts would load FITS files.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ['i‑band (dropout)', 'z‑band (detection)', 'Y‑band (detection)']
    for ax, title in zip(axes, titles):
        # Simulate a Gaussian blob
        y, x = np.ogrid[-5:6, -5:6]
        img = np.exp(-(x**2 + y**2) / 10.)
        if 'dropout' in title:
            img = img * 0.1  # much fainter in dropout band
        ax.imshow(img, cmap='gray_r', origin='lower')
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle('CR7 Dropout Visualization (DS9‑style)', fontsize=14)
    return fig

def main():
    """Run the full visualization."""
    print('CR7 DS9‑Style Visualizer')
    print('=' * 40)
    
    # 1. Simulate photometry
    filters, wavelengths, fluxes, errors = simulate_photometry()
    print(f'Filters: {filters}')
    print(f'Fluxes: {fluxes}')
    
    # 2. Plot SED
    fig_sed = plot_sed(filters, wavelengths, fluxes, errors)
    fig_sed.savefig('cr7_sed.png', dpi=150, bbox_inches='tight')
    print('SED plot saved as cr7_sed.png')
    
    # 3. Plot dropout images
    fig_img = plot_dropout_images()
    fig_img.savefig('cr7_dropout_panels.png', dpi=150, bbox_inches='tight')
    print('Dropout panels saved as cr7_dropout_panels.png')
    
    # 4. Show the plots (if running interactively)
    plt.show()

if __name__ == '__main__':
    main()