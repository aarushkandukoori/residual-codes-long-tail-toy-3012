"""Figure for the toy illustration on synthetic data (residual codes versus flat buckets).

Uses matplotlib with the Agg backend when it is installed. If matplotlib (or numpy,
which it needs) is missing, it falls back to a plain grayscale PNG drawn with the
standard library, so the demo always produces results/figure.png.
Inspired by Cui et al. (arXiv:2602.23012).
"""
import math

TITLE = "Synthetic data: residual codes vs one flat bucket set"
Y_LABELS = ("test MAE in log1p space", "training samples per class")


def make_figure(path, levels, left, right, k):
    """Draw two panels (error and samples per class versus depth). Returns backend name."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        _fallback(path, levels, left, right, k)
        return "built-in PNG writer"

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)
    styles = [("-", "o", "white"), ("--", "s", "black")]
    for ax, data, ylab in ((axes[0], left, Y_LABELS[0]), (axes[1], right, Y_LABELS[1])):
        for (ls, mk, face), (lab, ys) in zip(styles, data.items()):
            ys = [max(v, 0.5) for v in ys]
            ax.plot(levels, ys, color="black", linestyle=ls, marker=mk,
                    markerfacecolor=face, markeredgecolor="black", label=lab)
        ax.set_yscale("log")
        ax.set_xticks(levels)
        ax.set_xlabel(f"levels L (leaf cells = {k}^L)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(TITLE, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return "matplotlib"


def _fallback(path, levels, left, right, k):
    """Same two panels drawn pixel by pixel with tiny_png (no third-party packages)."""
    from tiny_png import Canvas

    cv = Canvas(900, 540)
    cv.text(20, 15, TITLE, scale=3)
    top, bot = 90, 450
    panels = [(70, 420, left, Y_LABELS[0]), (520, 870, right, Y_LABELS[1])]
    for x0, x1, data, ylab in panels:
        cv.text(x0, top - 22, ylab, scale=2)
        cv.rect(x0, top, x1, bot)
        vals = [max(v, 0.5) for ys in data.values() for v in ys]
        lo = math.floor(math.log10(min(vals)))
        hi = math.ceil(math.log10(max(vals)))
        if hi == lo:
            hi += 1

        def py(v, lo=lo, hi=hi):
            return round(bot - (math.log10(max(v, 0.5)) - lo) / (hi - lo) * (bot - top))

        def px(l, x0=x0, x1=x1):
            span = max(1, levels[-1] - levels[0])
            return round(x0 + 20 + (l - levels[0]) / span * (x1 - x0 - 40))

        for e in range(lo, hi + 1):
            y = py(10.0 ** e)
            cv.line(x0 - 4, y, x0, y)
            lab = f"{10.0 ** e:g}"
            cv.text(x0 - 6 - len(lab) * 8, y - 5, lab, scale=2)
        for l in levels:
            cv.line(px(l), bot, px(l), bot + 4)
            cv.text(px(l) - 3, bot + 8, str(l), scale=2)
        cv.text(x0 + 40, bot + 26, f"levels L (leaf cells = {k}^L)", scale=2)

        for idx, (lab, ys) in enumerate(data.items()):
            pts = [(px(l), py(v)) for l, v in zip(levels, ys)]
            for (ax_, ay), (bx, by) in zip(pts, pts[1:]):
                cv.line(ax_, ay, bx, by, dash=0 if idx == 0 else 6, width=2)
            for x, y in pts:
                if idx == 0:
                    cv.fill_rect(x - 4, y - 4, x + 4, y + 4, 255)
                    cv.rect(x - 4, y - 4, x + 4, y + 4)
                else:
                    cv.fill_rect(x - 4, y - 4, x + 4, y + 4, 0)
            prefix = "solid, open: " if idx == 0 else "dashed, filled: "
            cv.text(x0, 494 + idx * 18, prefix + lab, scale=2)
    cv.save(path)
