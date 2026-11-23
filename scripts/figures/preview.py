"""Draw one figure and open it in the browser, to check a layout change (23 Nov 2026).

    preview.py FIGURE [--results <Paper/paper_results>] [--crop x0,y0,x1,y1] [--dpi 220] [--out <png>] [--no-open]

FIGURE is one of FIGURES below. The figure is drawn by its script from the finished figure data ($RESULTS/figdata/...;
--results, else the RESULTS environment variable), turned into a PNG with pdftoppm and opened in the default browser.
--crop keeps part of the page, as fractions of its width and height from the top left (0.55,0,1,0.52: Fig. 4c). The PNG
goes to a temporary directory unless --out; the paper's figures are not touched (copy the PDF printed at the end into
the paper's figures/ to update it). None of the tests draw a figure, so a layout-only change to a drawing script is
checked this way, by eye, without the test suite.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
# figure: (drawing script, figure-data folder under $RESULTS/figdata, extra arguments as (flag, file name or None))
FIGURES = {
    "fig1": ("fig1.py", "fig1", ()),
    "fig2": ("fig_act1.py", "act1", ()),
    "fig3": ("fig_act2.py", "act2", ()),
    "fig4": ("fig_act3.py", "act3", ()),
    "fig5": ("fig5_methods.py", "fig5", ()),
    "figS1": ("figS_act1.py", "act1", ()),
    "figS2": ("figS_act2.py", "act2", ()),
    "figS3": ("figS_act3.py", "act3", (("--out-training", "figS_act3_training.pdf"),
                                       ("--out-steps", "figS_act3_steps.pdf"), ("--textdata", None))),
    "figS_behaviour": ("figS_behaviour.py", "act1", ()),
    "prereturn_fade": ("fig_prereturn_fade.py", "prereturn_fade", ()),
}


def parse_crop(text):
    """(x0, y0, x1, y1) as fractions of the page, 0 <= x0 < x1 <= 1 and the same for y."""
    parts = text.split(",")
    if len(parts) != 4:
        raise SystemExit(f"--crop {text}: expected x0,y0,x1,y1")
    x0, y0, x1, y1 = (float(p) for p in parts)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise SystemExit(f"--crop {text}: need 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=sorted(FIGURES))
    ap.add_argument("--results", default=os.environ.get("RESULTS"), help="the paper results folder (default: $RESULTS)")
    ap.add_argument("--crop", help="x0,y0,x1,y1 as fractions of the page")
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--out", help="where to write the PNG (default: a temporary directory)")
    ap.add_argument("--no-open", action="store_true", help="write the PNG without opening it")
    args = ap.parse_args(argv)
    if not args.results:
        raise SystemExit("no results folder: pass --results or set RESULTS")
    if shutil.which("pdftoppm") is None:
        raise SystemExit("pdftoppm (poppler) is needed to turn the PDF into a PNG")
    script, folder, extra = FIGURES[args.figure]
    data = os.path.join(args.results, "figdata", folder)
    if not os.path.isdir(data):
        raise SystemExit(f"no figure data at {data}")
    tmp = tempfile.mkdtemp(prefix=f"preview_{args.figure}_")
    pdf = os.path.join(tmp, f"{args.figure}.pdf")
    cmd = [sys.executable, os.path.join(HERE, script), "--data", data, "--out", pdf]
    for flag, name in extra:
        cmd += [flag, os.path.join(tmp, name) if name else os.path.join(args.results, "textdata")]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    png = args.out or os.path.join(tmp, f"{args.figure}.png")
    subprocess.run(["pdftoppm", "-r", str(args.dpi), "-png", "-singlefile", pdf, os.path.splitext(png)[0]], check=True)
    if args.crop:
        from PIL import Image
        x0, y0, x1, y1 = parse_crop(args.crop)
        im = Image.open(png)
        w, h = im.size
        im.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))).save(png)
    print(f"pdf {pdf}\npng {png}")
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(png))


if __name__ == "__main__":
    main()
