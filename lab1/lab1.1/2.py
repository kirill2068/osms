import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import decimate
from scipy.fft import fft, fftfreq
import soundfile as sf

# --- П.9: чтение ---
fs, y = wavfile.read('voice.wav')
if len(y.shape) > 1:
    y = y[:, 0]
print(f"dtype: {y.dtype}, shape: {y.shape}, fs: {fs} Гц")

# --- П.10: проверка fs ---
duration = len(y) / fs
print(f"Длительность: {duration:.2f} с, fs = {fs} Гц")

# --- П.11: downsample в 10 раз с антиалиасинговым фильтром ---
y_down = decimate(y, 10)
fs_down = fs / 10
sf.write('voice_down.wav', y_down, int(fs_down))
print("Сохранён voice_down.wav")

# --- П.12: спектры ---
def spectrum(signal, fs):
    N = len(signal)
    Y = fft(signal)
    freqs = fftfreq(N, 1 / fs)[:N // 2]
    amp = np.abs(Y[:N // 2]) / N * 2
    return freqs, amp

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

f1, a1 = spectrum(y, fs)
ax1.plot(f1, a1)
ax1.set_title('Спектр оригинала')
ax1.set_xlabel('Частота f, Гц')
ax1.set_ylabel('Амплитуда')
ax1.set_xlim(0, fs / 2)
ax1.grid()

f2, a2 = spectrum(y_down, fs_down)
ax2.plot(f2, a2)
ax2.set_title('Спектр после downsample x10')
ax2.set_xlabel('Частота f, Гц')
ax2.set_ylabel('Амплитуда')
ax2.set_xlim(0, fs_down / 2)
ax2.grid()

plt.tight_layout()
plt.show()