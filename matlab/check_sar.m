function check_sar()
% Independent base-MATLAB check of stripmap SAR focusing: raw data,
% range compression and time-domain backprojection of one point target.
c = 299792458; fc = 1.3e9; lam = c/fc; B = 100e6; fs = 120e6; Tp = 2e-6;
K = B/Tp; v = 100; La = 2; prf = 300; Na = 2048; R0 = 5000; theta = lam/La;
tau0 = 2*(R0 - 70)/c; Nr = 512; tau = tau0 + (0:Nr-1)/fs;
eta = ((0:Na-1) - Na/2)/prf;
ok = true;

% raw data and range compression
R = sqrt(R0^2 + (v*eta').^2);
inb = abs(atan2(v*eta', R0)) <= theta/2;
t = tau - 2*R/c;
S = inb .* (t >= 0 & t < Tp) .* exp(1i*pi*K*(t - Tp/2).^2) .* exp(-4i*pi*R/lam);
tr = (0:round(Tp*fs)-1)/fs;
H = conj(fft(exp(1i*pi*K*(tr - Tp/2).^2), Nr));
Src = ifft(fft(S, [], 2) .* H, [], 2);

% range resolution from the compressed pulse (upsampled through the spectrum)
w = width3db(Src(Na/2+1, :), c/(2*fs));
fprintf('range IRW %.3f m (theory %.3f m)\n', w, 0.886*c/(2*B));
ok = ok & report('range resolution', abs(w/(0.886*c/(2*B)) - 1) < 0.02);

% migration seen in the data against sqrt(R0^2 + (Ls/2)^2) - R0
[~, k] = max(abs(Src), [], 2); r = c*tau/2; on = any(abs(Src) > 0, 2);
Ls = 2*R0*tan(theta/2);
ok = ok & report('range migration', abs(max(r(k(on))) - min(r(k(on))) - (hypot(R0, Ls/2) - R0)) < c/(2*fs));

% backprojection onto a fine grid
up = 16; F = fft(Src, [], 2); Fp = zeros(Na, Nr*up);
Fp(:, 1:Nr/2) = F(:, 1:Nr/2); Fp(:, end-Nr/2+1:end) = F(:, Nr/2+1:end);
Sup = ifft(Fp, [], 2)*up;
xs = -6:0.05:6; rs = R0 + (-6:0.05:6);
[X, Rg] = ndgrid(xs, rs); img = zeros(size(X));
for n = 1:Na
    dx = v*eta(n) - X; Rn = sqrt(Rg.^2 + dx.^2);
    in = abs(atan2(dx, Rg)) <= theta/2;
    if ~any(in(:)), continue; end
    p = (2*Rn/c - tau0)*fs*up; kk = floor(p); f = p - kk;
    kk = min(max(kk, 0), Nr*up - 2);
    row = Sup(n, :);
    val = (1 - f).*row(kk + 1) + f.*row(kk + 2);
    img = img + in .* val .* exp(4i*pi*Rn/lam);
end
[~, m] = max(abs(img(:))); [i, j] = ind2sub(size(img), m);
fprintf('peak at x = %.2f m, R = %.2f m\n', xs(i), rs(j));
ok = ok & report('target position', abs(xs(i)) <= 0.05 & abs(rs(j) - R0) <= 0.05);
Ba = 4*v*sin(theta/2)/lam;
wa = width3db(img(:, j).', 0.05); wr = width3db(img(i, :), 0.05);
fprintf('azimuth IRW %.3f m (theory %.3f m), range IRW %.3f m\n', wa, 0.886*v/Ba, wr);
ok = ok & report('azimuth resolution', abs(wa/(0.886*v/Ba) - 1) < 0.02);
ok = ok & report('range resolution (image)', abs(wr/(0.886*c/(2*B)) - 1) < 0.02);

if ~ok, error('check_sar failed'); end
disp('check_sar: all PASS');
end

function w = width3db(cut, spacing)
% 3 dB width of a peak, after upsampling the cut 32x through its spectrum
n = numel(cut); up = 32;
F = fftshift(fft(cut)); Fp = zeros(1, n*up);
s0 = floor((n*up - n)/2); Fp(s0+1:s0+n) = F;
y = abs(ifft(ifftshift(Fp))); y = y/max(y); [~, p] = max(y);
l = p; while y(l) > 1/sqrt(2), l = l - 1; end
r = p; while y(r) > 1/sqrt(2), r = r + 1; end
xl = l + (1/sqrt(2) - y(l))/(y(l+1) - y(l));
xr = r - 1 + (y(r-1) - 1/sqrt(2))/(y(r-1) - y(r));
w = (xr - xl)*spacing/up;
end

function ok = report(name, cond)
ok = logical(cond);
if ok, s = 'PASS'; else, s = 'FAIL'; end
fprintf('%-26s %s\n', name, s);
end
