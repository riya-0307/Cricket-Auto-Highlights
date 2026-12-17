"""Audio excitement per 0.5 s: loudness (dB RMS) and high-band energy (crowd roar / commentator
shout, 1-4 kHz) z-scored against a rolling 120 s median baseline.  -> audio.csv"""
import sys, wave, numpy as np, pandas as pd
wav, out = sys.argv[1], sys.argv[2]
w = wave.open(wav); sr = w.getframerate(); n = w.getnframes()
x = np.frombuffer(w.readframes(n), np.int16).astype(np.float32) / 32768
hop = sr // 2; m = len(x) // hop; x = x[: m * hop].reshape(m, hop)
rms = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-6)
F = np.fft.rfft(x * np.hanning(hop), axis=1); f = np.fft.rfftfreq(hop, 1 / sr)
band = 10 * np.log10((np.abs(F[:, (f > 1000) & (f < 4000)]) ** 2).sum(1) + 1e-9)
def rz(v, win=240):
    s = pd.Series(v); med = s.rolling(win, center=True, min_periods=20).median()
    mad = (s - med).abs().rolling(win, center=True, min_periods=20).median() * 1.4826 + 1e-3
    return ((s - med) / mad).values
ex = 0.5 * rz(rms) + 0.5 * rz(band)
pd.DataFrame({"t": np.arange(m) * 0.5, "db": rms, "band_db": band, "excite": ex}).to_csv(out, index=False, float_format="%.3f")
print("audio", m / 7200, "h; excite p95", np.nanpercentile(ex, 95))
