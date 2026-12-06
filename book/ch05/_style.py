"""Common settings of the Chapter 5 figures (svmono text width)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH_IN = 332.89723 / 72.27      # svmono text width in inches
plt.rcParams.update({"font.family": "serif", "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})

# convex pentagon of Figures 1.6 and 3.2
PENTAGON = [(0.0, 0.0), (1.0, 0.0), (1.25, 0.72), (0.55, 1.15),
            (-0.15, 0.68)]
