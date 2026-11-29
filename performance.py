
import numpy as np
import matplotlib.pyplot as plt

# Sampling settings
fs = 500
duration = 10

t = np.linspace(0, duration, fs * duration, endpoint=False)

# Generate clean ECG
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

baseline = 0.2 * np.sin(2 * np.pi * 0.5 * t)
powerline = 0.1 * np.sin(2 * np.pi * 50 * t)
gaussian = 0.05 * np.random.randn(len(t))

reference = baseline + powerline
noisy_ecg = ecg + reference + gaussian

# LMS filter
order = 32
mu = 0.05

weights = np.zeros(order)
filtered = np.zeros(len(t))

for n in range(order - 1, len(t)):
    x = reference[n-order+1:n+1][::-1]

    estimated_noise = np.dot(weights, x)
    error = noisy_ecg[n] - estimated_noise

    weights += mu * error * x
    filtered[n] = error

# Ignore initial filter samples for fair comparison
start = order - 1

clean = ecg[start:]
noisy = noisy_ecg[start:]
output = filtered[start:]

# Calculate MSE
mse_before = np.mean((clean - noisy) ** 2)
mse_after = np.mean((clean - output) ** 2)

# Calculate SNR
def calculate_snr(signal, noise):
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    return 10 * np.log10(signal_power / noise_power)

snr_before = calculate_snr(clean, noisy - clean)
snr_after = calculate_snr(clean, output - clean)

# Display results
print("\nECG NOISE CANCELLATION PERFORMANCE")
print("----------------------------------")
print(f"SNR Before Filtering: {snr_before:.2f} dB")
print(f"SNR After Filtering:  {snr_after:.2f} dB")
print(f"MSE Before Filtering: {mse_before:.6f}")
print(f"MSE After Filtering:  {mse_after:.6f}")

print(f"\nSNR Improvement: {snr_after - snr_before:.2f} dB")

# Plot comparison
plt.figure(figsize=(12, 5))

plt.bar(
    ["Before Filtering", "After Filtering"],
    [snr_before, snr_after]
)

plt.title("SNR Comparison")
plt.ylabel("SNR (dB)")
plt.grid(axis="y")

plt.tight_layout()
plt.show()
