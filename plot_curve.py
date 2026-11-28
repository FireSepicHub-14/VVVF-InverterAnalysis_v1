import csv
import matplotlib.pyplot as plt

times = []
freqs = []

with open("inverter_freq_curve.csv", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        times.append(float(row["time_sec"]))
        freqs.append(float(row["freq_hz"]))

plt.figure(figsize=(10, 4))
plt.plot(times, freqs, linewidth=1.5)
plt.title("Extracted Inverter Frequency Curve")
plt.xlabel("Time (sec)")
plt.ylabel("Frequency (Hz)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("inverter_freq_curve.png", dpi=150)
plt.show()
