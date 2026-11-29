
import numpy as np
import matplotlib.pyplot as plt

# Sampling frequency
fs = 500
duration = 10

# Time array
t = np.linspace(0, duration, fs * duration, endpoint=False)

# Generate ECG signal
ecg = np.zeros_like(t)

heart_rate = 75
period = 60 / heart_rate

for beat in np.arange(0, duration, period):
    ecg += 0.15 * np.exp(-((t - (beat + 0.1)) / 0.025) ** 2)
    ecg -= 0.1 * np.exp(-((t - (beat + 0.18)) / 0.01) ** 2)
    ecg += 1.0 * np.exp(-((t - (beat + 0.2)) / 0.012) ** 2)
    ecg -= 0.25 * np.exp(-((t - (beat + 0.22)) / 0.012) ** 2)
    ecg += 0.3 * np.exp(-((t - (beat + 0.4)) / 0.05) ** 2)

# Generate different types of noise

# 1. Baseline wander
baseline_wander = 0.2 * np.sin(2 * np.pi * 0.5 * t)

# 2. Powerline interference
powerline_noise = 0.1 * np.sin(2 * np.pi * 50 * t)

# 3. Gaussian noise
np.random.seed(42)
gaussian_noise = 0.05 * np.random.randn(len(t))

# Combine all noise
total_noise = baseline_wander + powerline_noise + gaussian_noise

# Noisy ECG
noisy_ecg = ecg + total_noise

# Plot results
plt.figure(figsize=(14, 9))

plt.subplot(4, 1, 1)
plt.plot(t, ecg)
plt.title("Original ECG Signal")
plt.grid()

plt.subplot(4, 1, 2)
plt.plot(t, baseline_wander)
plt.title("Baseline Wander")
plt.grid()

plt.subplot(4, 1, 3)
plt.plot(t, powerline_noise)
plt.title("Powerline Interference")
plt.grid()

plt.subplot(4, 1, 4)
plt.plot(t, noisy_ecg)
plt.title("ECG Signal with Combined Noise")
plt.xlabel("Time (seconds)")
plt.grid()

plt.tight_layout()
plt.show()
