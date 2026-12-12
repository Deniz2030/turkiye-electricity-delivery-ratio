"""Draw the method flow diagram from a layout spec, as a 300-dpi PNG (for the manuscript),
as PDF and EPS (vector, for the journal), and as an editable draw.io file. Usage: python flowchart.py <outdir>"""
import sys, html
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, INK2, BAND, MODEL, BENCH = "#1a1a1a", "#555555", "#f3f3f1", "#e6e6e3", "#ffffff"
FS = 7.6
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42})


def render(spec, png, drawio):
    W, H = spec["size"]
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cells = []; nid = [2]
    def new_id():
        nid[0] += 1; return f"c{nid[0]}"
    S = 96  # draw.io px per inch
    # bands
    for (y0, y1, lab) in spec["bands"]:
        ax.add_patch(Rectangle((0.02, y0), W - 0.04, y1 - y0, fc=BAND, ec="none", zorder=0))
        ax.text(0.17, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=FS + 0.4, fontweight="bold", color=INK2)
        cells.append(f'<mxCell id="{new_id()}" value="{html.escape(lab)}" style="rounded=0;whiteSpace=wrap;html=1;fillColor={BAND};strokeColor=none;'
                     f'horizontal=0;align=center;verticalAlign=middle;fontStyle=1;fontSize=10;fontColor={INK2};labelPosition=left;spacingLeft=4;" vertex="1" parent="1">'
                     f'<mxGeometry x="{0.02*S:.0f}" y="{y0*S:.0f}" width="{(W-0.04)*S:.0f}" height="{(y1-y0)*S:.0f}" as="geometry"/></mxCell>')
    ids = {}
    for k, b in spec["boxes"].items():
        x, y, w, h = b["xywh"]; kind = b.get("kind", "box")
        if kind == "hub":
            cid = new_id(); ids[k] = cid
            cells.append(f'<mxCell id="{cid}" value="" style="shape=waypoint;fillColor=none;strokeColor={INK};size=2;" vertex="1" parent="1">'
                         f'<mxGeometry x="{(x+w/2)*S-2:.0f}" y="{y*S-2:.0f}" width="4" height="4" as="geometry"/></mxCell>')
            continue
        fc = {"box": "white", "model": MODEL, "bench": BENCH, "note": "white"}[kind]
        ls = "--" if kind in ("bench", "note") else "-"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=INK, lw=0.8, ls=ls, zorder=2))
        lines = b["text"].split("\n")
        # title bold, rest regular
        n = len(lines); lh = FS * 1.32 / 72
        y0 = y + h / 2 - (n - 1) * lh / 2
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y0 + i * lh, t, ha="center", va="center", fontsize=FS, color=INK,
                    fontweight="bold" if i == 0 else "normal", zorder=3)
        cid = new_id(); ids[k] = cid
        val = "<b>" + html.escape(lines[0]) + "</b>" + "".join("<br>" + html.escape(t) for t in lines[1:])
        style = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;fillColor={fc};strokeColor={INK};fontColor={INK};fontSize=10;"
                 + ("dashed=1;" if ls == "--" else ""))
        cells.append(f'<mxCell id="{cid}" value="{html.escape(val)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x*S:.0f}" y="{y*S:.0f}" width="{w*S:.0f}" height="{h*S:.0f}" as="geometry"/></mxCell>')
    def is_hub(k):
        return spec["boxes"][k].get("kind") == "hub"
    for a in spec["arrows"]:
        s, t = a[0], a[1]; side = a[2] if len(a) > 2 else "v"
        xs, ys, ws, hs = spec["boxes"][s]["xywh"]; xt, yt, wt, ht = spec["boxes"][t]["xywh"]
        if side == "v":
            p0, p1 = (xs + ws / 2, ys + hs), (xt + wt / 2, yt)
            if abs(p0[0] - p1[0]) > 1e-3:  # orthogonal elbow
                # one shared horizontal bus per junction, clear of the arrow heads so that each has a solid stem
                ym = yt if is_hub(t) else ys if is_hub(s) else p1[1] - 0.16
                ax.plot([p0[0], p0[0], p1[0]], [p0[1], ym, ym], color=INK, lw=0.8, zorder=1)
                p0 = (p1[0], ym)
        else:
            p0, p1 = (xs + ws, ys + hs / 2), (xt, yt + ht / 2)
            if abs(p0[1] - p1[1]) > 1e-3:
                xm = (p0[0] + p1[0]) / 2
                ax.plot([p0[0], xm, xm], [p0[1], p0[1], p1[1]], color=INK, lw=0.8, zorder=1)
                p0 = (xm, p1[1])
        if spec["boxes"][t].get("kind") == "hub":
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=INK, lw=0.8, zorder=1)
        else:
            ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=1)
        cells.append(f'<mxCell id="{new_id()}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow={"none" if spec["boxes"][t].get("kind") == "hub" else "block"};endFill=1;'
                     f'strokeColor={INK};" edge="1" parent="1" source="{ids[s]}" target="{ids[t]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    fig.savefig(png, dpi=300)
    fig.savefig(Path(png).with_suffix(".pdf")); fig.savefig(Path(png).with_suffix(".eps"))
    plt.close(fig)
    Path(drawio).write_text('<mxfile host="app.diagrams.net"><diagram name="Page-1"><mxGraphModel dx="1000" dy="800" grid="1" '
                            'gridSize="10" page="1" pageWidth="827" pageHeight="1169"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
                            + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>", encoding="utf-8")


def row(xl, xr, y, h, keys, gap=0.12):
    n = len(keys); w = (xr - xl - gap * (n - 1)) / n
    return {k: (xl + i * (w + gap), y, w, h) for i, k in enumerate(keys)}


XL, XR = 0.42, 6.88
# ------------------------------------------------------------------ flow diagram
b = {}
r = row(XL, XR, 0.18, 0.62, ["src", "ratio", "dec"])
b["src"] = dict(xywh=r["src"], text="Official series\nTEİAŞ production, generation and\nbalance; TEDAŞ consumption; WDI")
b["ratio"] = dict(xywh=r["ratio"], text="Ratio R = EC / EP, 1975–2022\n1976–1979 estimated and back-tested\non 152 interpolated years", kind="note")
b["dec"] = dict(xywh=r["dec"], text="Exact decomposition of R, 1993–2024\nown use, transmission and\ndistribution losses, net trade")
r = row(XL, XR, 1.10, 0.74, ["dir", "uni", "ind"])
b["dir"] = dict(xywh=r["dir"], text="Direct multivariate models\nten inputs: EP, population,\nfive shares, GDP, trade\nLR | ANN (MLP, 10 seeds)", kind="model")
b["uni"] = dict(xywh=r["uni"], text="Direct univariate models\nARIMA (AICc, parsimony rule)\nnaive (no change)\nnaive drift", kind="model")
b["ind"] = dict(xywh=r["ind"], text="Indirect ratio\nARIMA forecast of EC divided by\nARIMA forecast of EP\n(coherence check)", kind="model")
r = row(XL, XR, 2.16, 0.62, ["ho", "ro", "ex"])
b["ho"] = dict(xywh=r["ho"], text="Chronological hold-out\ntraining 1975–2012,\ntest 2013–2022")
b["ro"] = dict(xywh=r["ro"], text="Rolling-origin evaluation\norigins 2008–2015,\nhorizons 1–7 years")
b["ex"] = dict(xywh=r["ex"], text="Ex-post check\nofficial ratios 2023 and 2024;\nre-run with realised inputs")
r = row(XL, XR, 3.08, 0.62, ["lo", "hi", "s80"])
b["lo"] = dict(xywh=r["lo"], text="Perturbation −1.9 pp\nR in 1976–1979 lowered", kind="note")
b["hi"] = dict(xywh=r["hi"], text="Perturbation +1.9 pp\nR in 1976–1979 raised", kind="note")
b["s80"] = dict(xywh=r["s80"], text="Sample from 1980\npublished values only", kind="note")
b["hubM"] = dict(xywh=(XL, 2.00, XR - XL, 0), kind="hub", text="")
b["hubE"] = dict(xywh=(XL, 2.92, XR - XL, 0), kind="hub", text="")
b["fc"] = dict(xywh=(XL + 1.2, 4.02, XR - XL - 2.4, 0.5), text="Forecasts of R, 2023–2035 (input scenario from TUEP and trends)\ndirect vs indirect path; feasibility check R ≤ 1")
b["hubF"] = dict(xywh=(XL, 4.82, XR - XL, 0), kind="hub", text="")
r = row(XL, XR, 4.98, 0.62, ["whatif", "attr", "pvo"])
b["whatif"] = dict(xywh=r["whatif"], text="What-if use of saved models\ncoal, Akkuyu and GDP\nexamples", kind="bench")
b["attr"] = dict(xywh=r["attr"], text="Attribution of direct models\nexact gradients, integrated\ngradients (2012–2022, plan path)")
b["pvo"] = dict(xywh=r["pvo"], text="Plan versus outcome 2023–2025\nrealised inputs; tested against\nobserved R and the balance")
b["hubP"] = dict(xywh=(XL, 5.88, XR - XL, 0), kind="hub", text="")
r = row(XL, XR, 6.04, 0.66, ["chk", "relief"])
b["chk"] = dict(xywh=r["chk"], text="Coherence check of a forecast pair\ndistribution loss implied by each\n2035 forecast of R, Eq. (6)")
b["relief"] = dict(xywh=r["relief"], text="Loss-reduction scenarios, 2035\ndistribution losses of 5% and 4%:\nenergy and peak-load relief, Eq. (7)")
SPEC = dict(size=(7.0, 6.86), boxes=b,
          bands=[(0.08, 0.90, "Data"), (1.00, 1.94, "Models"), (2.06, 2.88, "Evaluation"), (2.98, 3.80, "Sensitivity"), (3.92, 4.62, "Forecast"), (4.80, 5.70, "Attribution"), (5.90, 6.78, "Planning")],
          arrows=[("src", "ratio", "h"), ("ratio", "dec", "h"), ("ratio", "dir"), ("ratio", "uni"), ("ratio", "ind"),
                  ("dir", "hubM"), ("uni", "hubM"), ("ind", "hubM"), ("hubM", "ho"), ("hubM", "ro"), ("hubM", "ex"),
                  ("ho", "hubE"), ("ro", "hubE"), ("ex", "hubE"), ("hubE", "lo"), ("hubE", "hi"), ("hubE", "s80"), ("hi", "fc"),
                  ("fc", "hubF"), ("hubF", "whatif"), ("hubF", "attr"), ("hubF", "pvo"),
                  ("whatif", "hubP"), ("attr", "hubP"), ("pvo", "hubP"), ("hubP", "chk"), ("hubP", "relief")])

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    render(SPEC, out / "fig_flow.png", out / "fig_flow.drawio")
    print("ok")
