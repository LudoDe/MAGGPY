"""Accumulate luminosity survival differences in (flux, observed peak) bins."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _survival(table, index):
    if index <= 0.0:
        return table[0]
    if index >= len(table) - 1:
        return table[-1]
    left = int(index)
    return table[left] + (index - left) * (table[left + 1] - table[left])


@njit(cache=True, nogil=True)
def _fold(mean, sigma, scales, table, mr_weights, rest_peak, peak_weight, offsets, peaks):
    band_count = 7
    counts = np.zeros((len(mr_weights), 7, 8))
    norm = np.sqrt(2 * np.pi) * sigma
    for i in range(len(rest_peak)):
        for j in range(len(peak_weight)):
            w = peak_weight[j] * np.exp(-0.5 * ((rest_peak[i, j] - mean) / sigma) ** 2) / norm
            if w < 1e-14:
                continue
            peak_bin = peaks[j]
            for channel in range(len(mr_weights)):
                previous = _survival(table, scales[channel] - offsets[i, j, 0])
                for flux_bin in range(7):
                    following = 0.0
                    if flux_bin < 6:
                        following = _survival(table, scales[channel] - offsets[i, j, flux_bin + 1])
                    weighted = w * (previous - following)
                    previous = following
                    count = weighted * mr_weights[channel, i]
                    counts[channel, flux_bin, 0] += count
                    if 0 <= peak_bin < band_count:
                        counts[channel, flux_bin, peak_bin + 1] += count
    return counts
