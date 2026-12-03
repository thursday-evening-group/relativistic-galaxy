import matplotlib as mpl
from matplotlib import font_manager as fm
for f in ["texgyrepagella-regular.otf", "texgyrepagella-italic.otf", "texgyrepagella-bold.otf", "texgyrepagella-bolditalic.otf"]:
    try:                                   # TeX Gyre Pagella, if installed where TeX Live on Linux puts it
        fm.fontManager.addfont("/usr/share/texmf/fonts/opentype/public/tex-gyre/" + f)
    except Exception:
        pass
mpl.rcParams.update({
    "font.family": "TeX Gyre Pagella", "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Pagella", "mathtext.it": "TeX Gyre Pagella:italic", "mathtext.bf": "TeX Gyre Pagella:bold",
    "font.size": 10, "axes.labelsize": 10.5, "axes.titlesize": 10.5, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
ACCENT, REST, INK, MUTED = "#8A4208", "#5A6D93", "#171c27", "#586174"
ETA_COLOURS = ["#9aa3b5", "#5A6D93", "#2f7f6f", "#8A4208", "#b8322a"]
