"""Common settings of the Chapter 25 figures (svmono text width)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH_IN = 332.89723 / 72.27      # svmono text width in inches
plt.rcParams.update({"font.family": "serif", "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})
