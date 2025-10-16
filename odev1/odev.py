import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from scipy import signal

# ---- Ses dosyalarını oku ----
x1, fs1 = sf.read("22253059_kayit1.wav")
x2, fs2 = sf.read("22253059_kayit2.wav")

# ---- Stereo ise mono yap ----
if x1.ndim > 1:
    x1 = np.mean(x1, axis=1)
if x2.ndim > 1:
    x2 = np.mean(x2, axis=1)

# ---- İstatistiksel özellikler ----
def compute_stats(x):
    return {
        "max": np.max(x),
        "min": np.min(x),
        "std": np.std(x),
        "energy": np.sum(x**2),
        "power": np.mean(x**2)
    }

stats1 = compute_stats(x1)
stats2 = compute_stats(x2)

print("Kayıt 1 İstatistikleri:", stats1)
print("Kayıt 2 İstatistikleri:", stats2)

# ---- Dalga formları ----
t1 = np.arange(len(x1)) / fs1
t2 = np.arange(len(x2)) / fs2

plt.figure(figsize=(10,4))
plt.plot(t1, x1)
plt.title("Kayıt 1 Dalga Formu")
plt.xlabel("Zaman [s]")
plt.ylabel("Genlik")
plt.show()

plt.figure(figsize=(10,4))
plt.plot(t2, x2)
plt.title("Kayıt 2 Dalga Formu")
plt.xlabel("Zaman [s]")
plt.ylabel("Genlik")
plt.show()

# ---- Bağımsız değişken dönüşümleri ----
x1_rev = x1[::-1]                       # Zaman tersleme
x1_fast = signal.resample(x1, len(x1)//3)  # 3x hızlandır
x1_slow = signal.resample(x1, len(x1)*3)   # 1/3x yavaşlat
shift_samples = int(0.5*fs1)               
x1_shift = np.concatenate((np.zeros(shift_samples), x1))  # Öteleme

plt.figure(figsize=(12,8))
plt.subplot(2,2,1); plt.plot(x1_rev); plt.title("Zaman Tersleme")
plt.subplot(2,2,2); plt.plot(x1_fast); plt.title("3x Hızlandırma")
plt.subplot(2,2,3); plt.plot(x1_slow); plt.title("1/3x Yavaşlatma")
plt.subplot(2,2,4); plt.plot(x1_shift); plt.title("0.5s Öteleme")
plt.tight_layout(); plt.show()

# ---- Otokorelasyon ----
def autocorr(x):
    r = np.correlate(x, x, mode="full")
    r = r / np.max(np.abs(r))
    lags = np.arange(-len(x)+1, len(x))
    return lags, r

lags1, r1 = autocorr(x1)
lags2, r2 = autocorr(x2)

plt.figure(figsize=(10,4))
plt.plot(lags1/fs1, r1)
plt.title("Kayıt 1 Otokorelasyon")
plt.xlabel("Gecikme [s]")
plt.ylabel("Korelasyon")
plt.show()

plt.figure(figsize=(10,4))
plt.plot(lags2/fs2, r2)
plt.title("Kayıt 2 Otokorelasyon")
plt.xlabel("Gecikme [s]")
plt.ylabel("Korelasyon")
plt.show()

# ---- Çapraz korelasyon ----
r12 = np.correlate(x1, x2, mode="full")
r12 = r12 / np.max(np.abs(r12))
lags12 = np.arange(-len(x2)+1, len(x1))

plt.figure(figsize=(10,4))
plt.plot(lags12/fs1, r12)
plt.title("Çapraz Korelasyon (Kayıt 1 & 2)")
plt.xlabel("Gecikme [s]")
plt.ylabel("Korelasyon")
plt.show()
