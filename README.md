# sar-imaging

[![checks](https://github.com/VedaMahi321/sar-imaging/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/sar-imaging/actions/workflows/checks.yml)

Stripmap synthetic aperture radar from scratch, in NumPy and in base MATLAB.

The code simulates the raw echoes of point targets and compresses them in
range. It then focuses the image twice:
- with the **range-Doppler algorithm (RDA)**, including range cell migration
  correction (RCMC);
- with **time-domain backprojection**, which uses the exact geometry and
  serves as the reference.

Every number below is checked against theory in the tests.

## Model

The platform flies along track at speed `v` and looks broadside, with no
squint. A point at along-track position `x0` and closest slant range `R0`
has the range history

```
R(eta) = sqrt(R0^2 + (v eta - x0)^2)
s(tau, eta) = w(eta) rect((tau - 2R/c)/Tp) exp(j pi K (tau - 2R/c - Tp/2)^2) exp(-j 4 pi R / lam)
```

`w(eta)` is a rectangular beam `lam / La` wide.

Default system (L band, chosen so that range migration is large):

| Parameter | Value |
|---|---|
| Carrier | 1.3 GHz (wavelength 0.231 m) |
| Pulse | 100 MHz LFM, 2 us, sampled at 120 MHz |
| Platform | 100 m/s, pulse rate 300 Hz |
| Antenna | 2 m long |
| Scene | 5 km slant range |
| Synthetic aperture | 577 m |
| Range migration | 8.32 m, against a 1.5 m range cell |

## Algorithms

- **Range compression**: matched filter applied in the frequency domain.
- **RDA**: an azimuth FFT takes the data to the range-Doppler domain, where a
  target at `R0` sits at `R0 / D(f)`, with `D(f) = sqrt(1 - (lam f / 2v)^2)`.
  - RCMC reads the data at that range with a 16-tap windowed-sinc
    interpolator.
  - The azimuth matched filter `exp(j 4 pi R0 (D - 1) / lam)` removes only the
    range history. The focused pixel keeps the target's own phase, so no
    phase ramp appears across range.
- **Backprojection**: for every pixel and every pulse, the code reads the
  range-compressed echo at `2R/c` (range upsampled 8x, then linear
  interpolation), removes the phase `4 pi R / lam`, and sums.

## Checks (Python `pytest` and independent base MATLAB `check_sar`)

| Check | Theory | Python | MATLAB (backprojection) |
|---|---|---|---|
| Range resolution of the compressed pulse | `0.886 c / 2B` = 1.328 m | 1.331 m, PSLR −13.25 dB | 1.333 m |
| Range migration across the aperture | `sqrt(R0² + (Ls/2)²) − R0` = 8.32 m | within one range sample | within one range sample |
| Azimuth resolution of the focused image | `0.886 v / Ba` = 0.886 m (≈ `0.886 La / 2`) | RDA 0.887 m, PSLR −13.26 dB | 0.886 m |
| Range resolution of the focused image | 1.328 m | RDA 1.339 m | 1.336 m |
| Positions of three targets | true `(x0, R0)` | within 0.1 m along track, 0.15 m in range | peak at (0.00, 5000.00) m |
| RDA against backprojection | same image | correlation of magnitudes > 0.99 | |
| RCMC when migration ≫ cell (8.3 m vs 1.5 m) | needed | without it: peak −9.9 dB, azimuth IRW 1.53 m, PSLR −5.3 dB | |
| RCMC when migration ≈ ⅓ cell (8 m antenna: 0.52 m) | barely needed | without it: peak loss < 1 dB | |

![Scene](docs/scene.png)

The left panel shows the range-compressed data, where each target traces its
migration curve. The middle panel is the RDA image without RCMC, where the
energy is smeared along that curve. The right panel is the RDA image with
RCMC: three focused points with `sinc` sidelobes in both directions.

## Run it

```
pip install .
pytest -q
python examples/focus_scene.py      # numbers above; saves docs/scene.png if matplotlib is installed
```

MATLAB (no toolboxes): `cd matlab; check_sar`.

## Limits

- Broadside geometry only: no squint, so the Doppler centroid is zero.
- The beam is rectangular and the scene is point targets. There is no
  speckle, no motion error and no antenna weighting.
- Secondary range compression is not applied. That is fine at this
  bandwidth and beamwidth: the measured range IRW is within 1% of theory.

## References

- I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture
  Radar Data*, Artech House, 2005.
- M. Soumekh, *Synthetic Aperture Radar Signal Processing with MATLAB
  Algorithms*, Wiley, 1999.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, McGraw-Hill.

## Licence

MIT.
