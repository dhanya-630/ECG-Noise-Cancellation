
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# Sampling frequency
fs = 500

# Duration of ECG signal
duration = 10

# Time array
t = np.linspace(0, duration, fs * duration, endpoint=False)

# Generate simulated ECG signal
ecg = np.zeros_like(t)

# Heart rate (beats per minute)
heart_rate = 75

# Time between heartbeats
period = 60 / heart_rate

# Generate ECG waveform
for beat in np.arange(0, duration, period):

    # P wave
    ecg += 0.15 * np.exp(-((t - (beat + 0.1)) / 0.025) ** 2)

    # Q wave
    ecg -= 0.1 * np.exp(-((t - (beat + 0.18)) / 0.01) ** 2)

    # R wave
    ecg += 1.0 * np.exp(-((t - (beat + 0.2)) / 0.012) ** 2)

    # S wave
    ecg -= 0.25 * np.exp(-((t - (beat + 0.22)) / 0.012) ** 2)

    # T wave
    ecg += 0.3 * np.exp(-((t - (beat + 0.4)) / 0.05) ** 2)

# Plot ECG signal
plt.figure(figsize=(12, 4))
plt.plot(t, ecg, color='blue')

plt.title("Original ECG Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()
plt.show()
