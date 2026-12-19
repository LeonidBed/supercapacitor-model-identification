"""Generate purely synthetic characteristics and a rectangular-pulse response."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.supercapacitor import REFERENCE, resistance, capacitance, regular_kernel, pulse

root = Path(__file__).resolve().parents[1]
t = np.geomspace(1e-3, 2000, 1000)
df = pd.DataFrame({"time_s": t, "R_ohm": resistance(t),
                   "C_F": capacitance(t), "z_regular_ohm_per_s": regular_kernel(t)})
df.to_csv(root / "data/model_demo.csv", index=False)

tp = np.r_[np.linspace(-1, 0, 20, endpoint=False),
           np.linspace(0, 60, 601, endpoint=False), np.linspace(60, 180, 1000)]
u = pulse(tp, 0.05, 60, REFERENCE)
fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
ax[0, 0].semilogx(t, df.R_ohm * 1000)
ax[0, 0].set(ylabel="R (mΩ)", xlabel="Time (s)")
ax[0, 1].semilogx(t, df.C_F)
ax[0, 1].set(ylabel="C (F)", xlabel="Time (s)")
ax[1, 0].loglog(t, df.z_regular_ohm_per_s)
ax[1, 0].set(ylabel="Regular kernel (Ω/s)", xlabel="Time (s)")
ax[1, 1].plot(tp, u * 1000)
ax[1, 1].set(ylabel="Voltage increment (mV)", xlabel="Time (s)")
for a in ax.flat:
    a.grid(alpha=.2)
fig.savefig(root / "figures/model_demo.png", dpi=180)
plt.close(fig)
print("Synthetic demonstration generated.")
