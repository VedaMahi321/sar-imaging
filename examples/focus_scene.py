"""Focus a three-target scene with the range-Doppler algorithm, with and without range cell
migration correction, print the impulse-response numbers and (if matplotlib is present) save
docs/scene.png."""
import numpy as np

from sarfs import SAR, C, raw_data, range_compress, rda, image_x, irw_pslr, peak_cut

s = SAR()
targets = [(0.0, 5000.0, 1.0), (25.0, 5030.0, 0.6), (-30.0, 4975.0, 0.8)]
Src = range_compress(s, raw_data(s, targets))
on, off = rda(s, Src), rda(s, Src, rcmc=False)
print(f"wavelength {s.lam:.3f} m, synthetic aperture {s.synthetic_aperture(5000):.0f} m, "
      f"range migration {s.migration(5000):.2f} m, range cell {s.range_res():.2f} m")
for name, img in [("RDA with RCMC", on), ("RDA without RCMC", off)]:
    wa, pa = irw_pslr(peak_cut(img, 0)[0], s.v / s.prf)
    wr, pr = irw_pslr(peak_cut(img, 1)[0], C / (2 * s.fs))
    print(f"{name:18s} azimuth IRW {wa:.3f} m PSLR {pa:6.2f} dB | range IRW {wr:.3f} m PSLR {pr:6.2f} dB | "
          f"peak {20*np.log10(np.abs(img).max()/np.abs(on).max()):6.2f} dB")
print(f"theory              azimuth IRW {0.886*s.v/s.azimuth_bandwidth():.3f} m | range IRW {0.886*s.range_res():.3f} m | PSLR -13.26 dB")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
x, r = image_x(s), s.r_axis()
rows = (x > -45) & (x < 40); cols = (r > 4960) & (r < 5045)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
ax[0].imshow(20 * np.log10(np.abs(Src[:, cols]) / np.abs(Src).max() + 1e-6), aspect="auto", vmin=-40, cmap="gray",
             extent=[r[cols][0], r[cols][-1], s.eta[-1] * s.v, s.eta[0] * s.v])
ax[0].set_title("range compressed: migration curves"); ax[0].set_xlabel("slant range (m)"); ax[0].set_ylabel("platform position (m)")
for a, img, t in [(ax[1], off, "RDA without RCMC"), (ax[2], on, "RDA with RCMC")]:
    a.imshow(20 * np.log10(np.abs(img[np.ix_(rows, cols)]) / np.abs(on).max() + 1e-6), aspect="auto", vmin=-40,
             cmap="gray", extent=[r[cols][0], r[cols][-1], x[rows][-1], x[rows][0]])
    a.set_title(t); a.set_xlabel("slant range (m)"); a.set_ylabel("along track (m)")
plt.tight_layout(); plt.savefig("docs/scene.png", dpi=120)
