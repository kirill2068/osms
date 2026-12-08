# п.8-12: голос из Audacity (voice.wav)
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import os
os.makedirs('images', exist_ok=True)  

Fs, y = wavfile.read('voice.wav')
if y.ndim > 1:
    y = y[:, 0]                     
y = y / np.abs(y).max()           
print('Fs =', Fs, 'Гц, отсчетов:', len(y))

duration = 9.7                    
print('Fs по формуле =', len(y) // duration, 'Гц')


def spectrum(x, fs):
    A = np.abs(np.fft.rfft(x)) / len(x)
    fr = np.fft.rfftfreq(len(x), 1 / fs)
    return fr, A / A.max()


def width(fr, A):
    return fr[A > 0.01 * A.max()].max()      


y1 = y[::10]
wavfile.write('voice_down.wav', Fs // 10, y1.astype(np.float32))  

fr, A = spectrum(y, Fs)
fr1, A1 = spectrum(y1, Fs // 10)
print('Макс. частота оригинала:', width(fr, A), 'Гц')
print('Макс. частота прореженного:', width(fr1, A1), 'Гц')

plt.figure()
plt.plot(np.arange(len(y)) / Fs, y)
plt.xlabel('t, с'); plt.ylabel('Амплитуда'); plt.grid()
plt.savefig('images/p08.png')

plt.figure()
plt.plot(fr, A, label='оригинал, Fs=%d' % Fs)
plt.plot(fr1, A1, label='прореженный, Fs=%d' % (Fs // 10))
plt.xlabel('f, Гц'); plt.ylabel('Magnitude'); plt.legend(); plt.grid()
plt.savefig('images/p12.png')
plt.show()