
import numpy as np
import matplotlib.pyplot as plt

# Sampling settings
fs = 500
duration = 10

t = np.linspace(0, duration, fs * duration, endpoint=False)

# Generate clean ECG signal
ecg = np.zeros_like(t)

heart_rate = 75
period = 60 / heart_rate

for beat in np.arange(0, duration, period):
    ecg += 0.15 * np.exp(-((t - (beat + 0.1)) / 0.025) ** 2)
    ecg -= 0.1 * np.exp(-((t - (beat + 0.18)) / 0.01) ** 2)
    ecg += 1.0 * np.exp(-((t - (beat + 0.2)) / 0.012) ** 2)
    ecg -= 0.25 * np.exp(-((t - (beat + 0.22)) / 0.012) ** 2)
    ecg += 0.3 * np.exp(-((t - (beat + 0.4)) / 0.05) ** 2)

# Generate noise
np.random.seed(42)

baseline_wander = 0.2 * np.sin(2 * np.pi * 0.5 * t)
powerline_noise = 0.1 * np.sin(2 * np.pi * 50 * t)
gaussian_noise = 0.05 * np.random.randn(len(t))

# Reference noise (correlated noise components)
reference_noise = baseline_wander + powerline_noise

# Noisy ECG
noisy_ecg = ecg + reference_noise + gaussian_noise

# LMS Adaptive Filter
filter_order = 32
mu = 0.05

weights = np.zeros(filter_order)

filtered_ecg = np.zeros(len(t))
estimated_noise = np.zeros(len(t))

for n in range(filter_order - 1, len(t)):

    # Input reference signal
    x = reference_noise[n-filter_order+1:n+1][::-1]

    # Estimate noise
    estimated_noise[n] = np.dot(weights, x)

    # Calculate error
    error = noisy_ecg[n] - estimated_noise[n]

    # Update filter coefficients
    weights += mu * error * x

    # Filtered ECG output
    filtered_ecg[n] = error

# Plot results
plt.figure(figsize=(14, 10))

plt.subplot(3, 1, 1)
plt.plot(t, ecg)
plt.title("Original ECG Signal")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(3, 1, 2)
plt.plot(t, noisy_ecg)
plt.title("Noisy ECG Signal")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(3, 1, 3)
plt.plot(t, filtered_ecg)
plt.title("ECG After LMS Adaptive Noise Cancellation")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.tight_layout()
plt.show()

print("Adaptive LMS filtering completed successfully!")
