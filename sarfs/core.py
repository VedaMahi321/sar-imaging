"""Stripmap SAR from scratch: raw data, range compression, range-Doppler
algorithm with range cell migration correction, and time-domain backprojection.

Geometry: the platform flies along x at speed v, broadside-looking, zero squint.
A point target at along-track position x0 and closest slant range R0 has range
    R(eta) = sqrt(R0^2 + (v*eta - x0)^2)
at slow time eta. The baseband echo of an LFM pulse (rate K, length Tp) is
    s(tau, eta) = w(eta) rect((tau - 2R/c)/Tp) exp(j pi K (tau - 2R/c - Tp/2)^2) exp(-j 4 pi R / lam)
with w(eta) = 1 while the target is inside a rectangular beam of width lam / La.
"""
import numpy as np

C = 299792458.0


class SAR:
    def __init__(self, fc=1.3e9, B=100e6, fs=120e6, Tp=2e-6, v=100.0, La=2.0, prf=300.0,
                 Rc=5000.0, swath=120.0, Na=2048):
        self.fc, self.B, self.fs, self.Tp, self.v, self.La, self.prf = fc, B, fs, Tp, v, La, prf
        self.lam = C / fc
        self.K = B / Tp
        self.Rc, self.swath, self.Na = Rc, swath, Na
        self.theta = self.lam / La                                 # beamwidth (rad)
        rcm = (Rc + swath / 2) * self.theta ** 2 / 8 * 1.2           # migration margin
        self.tau0 = 2 * (Rc - swath / 2 - 5) / C
        n = int(np.ceil((2 * (swath + 10 + rcm) / C + Tp) * fs))
        self.Nr = int(2 ** np.ceil(np.log2(n)))
        self.tau = self.tau0 + np.arange(self.Nr) / fs
        self.eta = (np.arange(Na) - Na / 2) / prf

    # theory
    def range_res(self):
        return C / (2 * self.B)

    def azimuth_bandwidth(self):
        return 4 * self.v * np.sin(self.theta / 2) / self.lam

    def synthetic_aperture(self, R0):
        return 2 * R0 * np.tan(self.theta / 2)

    def migration(self, R0):
        """Range walk from the beam centre to the aperture edge."""
        return np.hypot(R0, self.synthetic_aperture(R0) / 2) - R0

    def r_axis(self):
        """Slant range of each range-compressed sample (delay referenced to the pulse start)."""
        return C * self.tau / 2


def raw_data(sar, targets):
    """targets: list of (x0, R0, amplitude). Returns (Na, Nr) complex baseband raw data."""
    S = np.zeros((sar.Na, sar.Nr), complex)
    tau = sar.tau[None, :]
    for x0, R0, a in targets:
        dx = sar.v * sar.eta - x0
        R = np.sqrt(R0 ** 2 + dx ** 2)[:, None]
        inbeam = (np.abs(np.arctan2(dx, R0)) <= sar.theta / 2)[:, None]
        t = tau - 2 * R / C
        pulse = (t >= 0) & (t < sar.Tp)
        S += a * inbeam * pulse * np.exp(1j * np.pi * sar.K * (t - sar.Tp / 2) ** 2) * np.exp(-4j * np.pi * R / sar.lam)
    return S


def range_compress(sar, S):
    """Matched filter in range (FFT), peak of a target at sample (2R/c - tau0) * fs."""
    t = np.arange(int(round(sar.Tp * sar.fs))) / sar.fs
    rep = np.exp(1j * np.pi * sar.K * (t - sar.Tp / 2) ** 2)          # chirp centred on 0 Hz
    H = np.conj(np.fft.fft(rep, sar.Nr))
    return np.fft.ifft(np.fft.fft(S, axis=1) * H[None, :], axis=1)


def sinc_interp(y, x_new, taps=16):
    """Windowed-sinc interpolation of rows of y (sampled at integer positions) at fractional positions
    x_new (same shape as y, per row)."""
    n = y.shape[1]
    k0 = np.floor(x_new).astype(int)
    out = np.zeros(x_new.shape, complex)
    for j in range(-taps // 2 + 1, taps // 2 + 1):
        idx = k0 + j
        d = x_new - idx
        w = np.sinc(d) * (0.5 + 0.5 * np.cos(2 * np.pi * d / taps))       # Hann-windowed sinc
        valid = (idx >= 0) & (idx < n)
        vals = np.take_along_axis(y, np.clip(idx, 0, n - 1), axis=1)
        out += np.where(valid, w * vals, 0)
    return out


def rda(sar, Src, rcmc=True):
    """Range-Doppler algorithm. Input: range-compressed data (Na, Nr). Output: focused image whose
    rows are along-track positions x = v * eta (image_x) and columns are closest slant ranges R0 = r_axis()."""
    Sa = np.fft.fft(Src, axis=0)
    feta = np.fft.fftfreq(sar.Na, 1 / sar.prf)
    D = np.sqrt(1 - (sar.lam * feta / (2 * sar.v)) ** 2)[:, None]       # migration factor
    r = sar.r_axis()[None, :]
    if rcmc:
        # a target at R0 sits at R0 / D in the range-Doppler domain: read the data there
        pos = (r / D - r[0, 0]) * 2 * sar.fs / C
        Sa = sinc_interp(Sa, pos)
    # azimuth matched filter: removes the range history R0*D - R0 only, so the focused pixel keeps the
    # target's own phase exp(-j 4 pi R0 / lam) and no phase ramp appears across range bins
    Haz = np.exp(4j * np.pi * r * (D - 1) / sar.lam)
    return np.fft.ifft(Sa * Haz, axis=0)


def image_x(sar):
    """Along-track position of each image row after rda: row n is x = v * eta[n]."""
    return sar.v * sar.eta


def backprojection(sar, Src, xs, rs, up=8):
    """Time-domain backprojection onto the grid (xs along track, rs closest slant range).
    Exact geometry, no approximations; used as the reference image."""
    n = sar.Nr * up
    F = np.fft.fft(Src, axis=1)
    Fp = np.zeros((sar.Na, n), complex)
    h = sar.Nr // 2
    Fp[:, :h] = F[:, :h]
    Fp[:, -h:] = F[:, -h:]
    Sup = np.fft.ifft(Fp, axis=1) * up                                    # range-upsampled
    X, Rg = np.meshgrid(xs, rs, indexing="ij")
    img = np.zeros(X.shape, complex)
    xp = sar.v * sar.eta
    for i in range(sar.Na):
        dx = xp[i] - X
        R = np.sqrt(Rg ** 2 + dx ** 2)
        inbeam = np.abs(np.arctan2(dx, Rg)) <= sar.theta / 2
        if not inbeam.any():
            continue
        p = (2 * R / C - sar.tau0) * sar.fs * up
        k = np.floor(p).astype(int)
        f = p - k
        ok = inbeam & (k >= 0) & (k < n - 1)
        k = np.clip(k, 0, n - 2)
        val = (1 - f) * Sup[i, k] + f * Sup[i, k + 1]
        img += np.where(ok, val * np.exp(4j * np.pi * R / sar.lam), 0)
    return img


# ------------------------------------------------------------------ impulse response analysis
def irw_pslr(cut, spacing, up=32):
    """3 dB impulse response width (same units as spacing) and peak sidelobe ratio (dB) of a 1-D cut
    through a peak. The cut is upsampled by zero-padding its spectrum."""
    n = len(cut)
    F = np.fft.fftshift(np.fft.fft(cut))
    Fp = np.zeros(n * up, complex)
    s = (n * up - n) // 2
    Fp[s:s + n] = F
    y = np.abs(np.fft.ifft(np.fft.ifftshift(Fp))) * up
    p = np.argmax(y)
    y = y / y[p]
    yd = 20 * np.log10(np.maximum(y, 1e-12))
    # 3 dB width
    left = p
    while left > 0 and yd[left] > -3:
        left -= 1
    right = p
    while right < len(y) - 1 and yd[right] > -3:
        right += 1
    def cross(i0, i1):
        a, b = yd[i0], yd[i1]
        return i0 + (-3 - a) / (b - a) * (i1 - i0)
    w = cross(right - 1, right) - cross(left + 1, left)
    # first nulls, then the largest sidelobe outside them
    l = p
    while l > 0 and y[l - 1] < y[l]:
        l -= 1
    r = p
    while r < len(y) - 1 and y[r + 1] < y[r]:
        r += 1
    side = np.r_[y[:l], y[r + 1:]]
    pslr = 20 * np.log10(side.max()) if side.size else -np.inf
    return w * spacing / up, pslr


def peak_cut(img, axis, at=None):
    """1-D cut through the brightest pixel (or `at`), along axis 0 (azimuth) or 1 (range)."""
    i, j = np.unravel_index(np.argmax(np.abs(img)), img.shape) if at is None else at
    return (img[:, j] if axis == 0 else img[i, :]), (i, j)
