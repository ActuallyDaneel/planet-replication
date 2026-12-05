"""Fill the UZH A0 poster template (variant 2, portrait) with the model-design ablation (Claim 1).

    python report/scripts/build_poster.py [--template report/uzh-scientific-poster-a0-en.potx]

Run analyze.py and poster_figures.py first. Writes report/poster/poster.pptx: the template's second slide with
its text, figures, native bar chart and tables replaced, every number taken from report/data. The template's
fonts, colours, logo and grid are kept; its first slide is removed.
"""
import argparse
import copy
import io
import zipfile

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.oxml.ns import qn
from pptx.util import Pt

from common import DATA, REPORT

POSTER = REPORT / "poster"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


# ------------------------------------------------------------------------------------------------ helpers

def open_template(path):
    """python-pptx refuses a .potx, so relabel its main part as a presentation in memory."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"presentationml.template.main+xml", b"presentationml.presentation.main+xml")
            zout.writestr(item, data)
    buffer.seek(0)
    return Presentation(buffer)


def delete_slide(prs, index):
    ids = prs.slides._sldIdLst
    sld_id = ids[index]
    prs.part.drop_rel(sld_id.get(qn("r:id")))
    ids.remove(sld_id)


def shape(slide, shape_id):
    return next(s for s in slide.shapes if s.shape_id == shape_id)


def fill_paragraph(p, text):
    """Keep the paragraph's properties and its first run's formatting; replace the text.

    text is a string, or a list of (string, bold) runs. An empty string leaves an empty paragraph."""
    runs = p.findall(f"{A}r")
    proto = copy.deepcopy(runs[0].find(f"{A}rPr")) if runs else None
    if proto is None:
        end = p.find(f"{A}endParaRPr")
        proto = etree.Element(f"{A}rPr", dict(end.attrib)) if end is not None else etree.Element(f"{A}rPr")
    for element in runs + p.findall(f"{A}br") + p.findall(f"{A}fld"):
        p.remove(element)
    parts = [(text, None)] if isinstance(text, str) else text
    end = p.find(f"{A}endParaRPr")
    for value, bold in parts:
        if not value:
            continue
        run = etree.SubElement(p, f"{A}r")
        rpr = copy.deepcopy(proto)
        rpr.set("lang", "en-GB")
        if bold is not None:
            rpr.set("b", "1" if bold else "0")
        run.append(rpr)
        etree.SubElement(run, f"{A}t").text = value
        if end is not None:
            end.addprevious(run)


def fill_text(shape_, spec):
    """Rebuild a text frame from (prototype paragraph index, text) pairs, cloning the template's paragraphs so
    every heading, body and bullet keeps the template's own style."""
    body = shape_.text_frame._txBody
    paragraphs = body.findall(f"{A}p")
    protos = [copy.deepcopy(p) for p in paragraphs]
    for p in paragraphs:
        body.remove(p)
    for index, text in spec:
        p = copy.deepcopy(protos[index])
        fill_paragraph(p, text)
        body.append(p)


def fill_cell(cell, text, bold=None):
    tx = cell.text_frame._txBody
    paragraphs = tx.findall(f"{A}p")
    for p in paragraphs[1:]:
        tx.remove(p)
    fill_paragraph(paragraphs[0], [(text, bold)] if bold is not None else text)


def replace_picture(slide, shape_, image_path, alt_text):
    """Point a filled picture placeholder at a new image, uncropped (the image is made at the slot's size)."""
    blip = shape_._element.find(".//" + qn("a:blip"))
    old = blip.get(qn("r:embed"))
    _, rid = slide.part.get_or_add_image_part(str(image_path))
    blip.set(qn("r:embed"), rid)
    blip_fill = blip.getparent()
    for crop in blip_fill.findall(qn("a:srcRect")):
        blip_fill.remove(crop)
    slide.part.drop_rel(old)
    shape_._element.find(".//" + qn("p:cNvPr")).set("descr", alt_text)


def clone_textbox(slide, source, shape_id, x, y, w, h):
    element = copy.deepcopy(source._element)
    slide.shapes._spTree.append(element)
    new = slide.shapes[-1]
    element.find(".//" + qn("p:cNvPr")).set("id", str(shape_id))
    element.find(".//" + qn("p:cNvPr")).set("name", f"Textfeld {shape_id}")
    new.left, new.top, new.width, new.height = (Pt(v) for v in (x, y, w, h))
    return new


# ------------------------------------------------------------------------------------------------ content

def numbers():
    summary = pd.read_csv(DATA / "summary.csv")
    gaps = pd.read_csv(DATA / "gaps.csv")
    random = pd.read_csv(DATA / "random_baseline.csv").set_index("task")
    tuning = pd.read_csv(DATA / "tuning.csv").set_index(["variant", "setting"]).score
    at500 = summary[summary.episode == 500].set_index(["task", "condition", "variant"])["mean"]
    gap = gaps.set_index(["task", "condition", "variant"]).gap
    return at500, gap, random, tuning


def build(template, out):
    at500, gap, random, tuning = numbers()
    r = lambda v: f"{v:.0f}"
    prs = open_template(template)
    delete_slide(prs, 0)
    slide = prs.slides[0]

    # Header and title.
    fill_text(shape(slide, 22), [(0, "Department of Informatics")])
    # The title is one paragraph whose two lines are split by a line break (and a superscript "nd").
    first = shape(slide, 16).text_frame.paragraphs[0]._p
    fill_paragraph(first, "Does PlaNet need")
    line1 = first.findall(f"{A}r")[0]
    line2 = copy.deepcopy(line1)
    line2.find(f"{A}t").text = "randomness?"
    br = etree.Element(f"{A}br")
    br.append(copy.deepcopy(line1.find(f"{A}rPr")))
    line1.addnext(br)
    br.addnext(line2)
    for rpr in first.iter(f"{A}rPr"):
        rpr.attrib.pop("baseline", None)

    # Lead (bold, left of the hero figure).
    fill_text(shape(slide, 18), [
        (0, "PlaNet (Hafner et al., 2019) plans with a learned world model that has a deterministic and a "
            "stochastic part. The paper claims both are needed: without the stochastic part, “the agent "
            "does not learn”. But its baselines were never tuned."),
        (3, ""),
        (1, "We reimplemented PlaNet in PyTorch and gave every model the same tuning budget. The claim holds."),
    ])
    fill_text(shape(slide, 24), [(0, "github.com/swierlik/planet-replication")])
    fill_text(shape(slide, 25), [(0, "Fig.1: Test return during training, mean of 3 seeds (band: lowest to "
                                     "highest seed). Diamonds: the paper’s Fig. 4.")])
    replace_picture(slide, shape(slide, 11), POSTER / "fig_learning_curves.png",
                    "Learning curves of RSSM, SSM and the deterministic model on cartpole swingup and cheetah run.")

    # Column 1: the question.
    fill_text(shape(slide, 45), [
        (0, "The question"),
        (1, "The claim"),
        (2, "PlaNet’s recurrent state-space model (RSSM) carries memory in a deterministic GRU state and "
            "uncertainty in a sampled state. The paper compares it with a purely stochastic model (SSM) and a "
            "purely deterministic one, and finds both parts necessary (Section 5, Fig. 4)."),
        (3, ""),
        (4, "Why test it?"),
        (5, "The baselines ran at PlaNet’s own settings. The paper’s Appendix E even notes that ELU "
            "activations help them, yet the comparison uses ReLU. A gap could reflect tuning effort, not "
            "architecture."),
        (6, ""),
        (7, [("We ask: ", True), ("does the gap shrink with equal tuning? Does the deterministic model still "
             "fail to learn? Does the ranking change?", None)]),
    ])

    # Column 2: what we did.
    fill_text(shape(slide, 46), [
        (0, "What we did"),
        (1, "One agent, three world models"),
        (2, "Only the transition model changes. Encoder, decoder and the CEM planner are shared."),
        (3, ""),
        (4, [("RSSM: ", True), ("deterministic + stochastic", None)]),
        (5, [("SSM: ", True), ("stochastic only", None)]),
        (6, [("Deterministic: ", True), ("RSSM without sampling", None)]),
        (7, [("Tuning: ", True), ("ReLU/ELU × lr 10⁻³/3·10⁻⁴, for every model", None)]),
        (8, [("Tasks: ", True), ("cartpole swingup, cheetah run", None)]),
        (9, [("Runs: ", True), ("3 seeds × 500 episodes each", None)]),
        (10, [("Compute: ", True), ("41 runs, 239 A100 GPU-hours", None)]),
        (11, ""),
        (12, "Tuning used cartpole and a separate seed; the best setting then ran on both tasks. We score the "
             "mean of 10 test episodes at episode 500, and use a random policy as the yardstick for "
             "“learning”."),
    ])

    # Column 3: tuning, with the native chart.
    fill_text(shape(slide, 47), [
        (0, "Tuning barely helps"),
        (1, "Same budget for every model"),
        (2, f"Tuning kept the paper’s setting for RSSM and SSM. The deterministic model’s best "
            f"(ELU, 3·10⁻⁴) beat the paper’s by "
            f"{r(tuning[('det_mean', 'elu_3e-4')] - tuning[('det_mean', 'relu_1e-3')])} points."),
    ])
    chart = shape(slide, 57).chart
    models = [("rssm", "RSSM"), ("ssm", "SSM"), ("det_mean", "Det.")]
    categories = [f"{name}, {act}" for _, name in models for act in ("ReLU", "ELU")]
    data = CategoryChartData()
    data.categories = list(reversed(categories))  # Horizontal bars plot the first category at the bottom.
    # Series 0 is drawn lowest in each cluster in the template's light colour, so the paper's learning rate goes
    # second: dark and on top.
    for lr, label in (("3e-4", "lr 3·10⁻⁴"), ("1e-3", "lr 10⁻³")):
        values = [round(tuning[(v, f"{act.lower()}_{lr}")]) for v, _ in models for act in ("ReLU", "ELU")]
        data.add_series(label, list(reversed(values)))
    chart.replace_data(data)
    plot = chart._chartSpace.find(".//" + qn("c:barChart"))
    plot.find(qn("c:grouping")).set("val", "clustered")
    plot.find(qn("c:overlap")).set("val", "-5")
    plot.find(qn("c:gapWidth")).set("val", "60")
    chart.plots[0].has_data_labels = True
    labels = chart.plots[0].data_labels
    labels.show_value = True
    labels.font.size = Pt(20)
    labels.font.bold = True
    from pptx.enum.chart import XL_LABEL_POSITION
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    fill_text(shape(slide, 58), [(0, "Fig.2: Tuning score on cartpole (one seed, 250 episodes) for each activation "
                                     "and learning rate. The paper’s setting is ReLU, lr 10⁻³.")])

    # Column 3, below the chart: why the deterministic model fails (a clone of the authors box's style).
    why = clone_textbox(slide, shape(slide, 50), 60, 1599, 2418, 703, 150)
    fill_text(why, [
        (0, "Not a training artefact"),
        (1, "Training the deterministic transition properly improves its one-step prediction, but the agent "
            "still scores 229, against 667 for RSSM."),
    ])

    # Middle bottom: results and the table.
    fill_text(shape(slide, 48), [
        (0, "The claim holds"),
        (1, f"RSSM > SSM > deterministic for every seed, on both tasks, with and without tuning. After tuning the "
            f"deterministic model’s gap to RSSM is {r(gap[('cartpole_swingup', 'tuned', 'det_mean')])} "
            f"instead of {r(gap[('cartpole_swingup', 'paper', 'det_mean')])} (cartpole) and "
            f"{r(gap[('cheetah_run', 'tuned', 'det_mean')])} instead of {r(gap[('cheetah_run', 'paper', 'det_mean')])} "
            f"(cheetah). It never beats a random policy."),
    ])
    table = shape(slide, 49).table
    fill_cell(table.cell(0, 1), "Test return, episode 500")
    for c, text in enumerate(["", "Paper settings", "Tuned", "Gap to RSSM"]):
        fill_cell(table.cell(1, c), text)
    row = 2
    for task, name in (("cartpole_swingup", "Cartpole swingup"), ("cheetah_run", "Cheetah run")):
        fill_cell(table.cell(row, 0), name)
        for c in (1, 2, 3):
            fill_cell(table.cell(row, c), "")
        for i, (variant, label) in enumerate([("rssm", "RSSM (PlaNet)"), ("ssm", "SSM"),
                                              ("det_mean", "Deterministic"), (None, "Random policy")]):
            cells = [label]
            if variant is None:
                value = r(random.loc[task, "random_mean"])
                cells += [value, value, "–"]
            else:
                cells += [r(at500[(task, "paper", variant)]), r(at500[(task, "tuned", variant)]),
                          "–" if variant == "rssm" else r(gap[(task, "tuned", variant)])]
            for c, text in enumerate(cells):
                fill_cell(table.cell(row + 1 + i, c), text)
        row += 5

    # Bottom left: reward prediction.
    replace_picture(slide, shape(slide, 13), POSTER / "fig_prediction.png",
                    "Reward prediction error over 12 imagined steps for RSSM, SSM and the deterministic model.")
    fill_text(shape(slide, 59), [(0, "Fig.3: Reward error over the 12-step planning horizon. The deterministic "
                                     "model is already wrong one step ahead.")])

    # Authors, code, references.
    fill_text(shape(slide, 50), [
        (0, "Authors"),
        (1, "Igor Swierlikowski, Andreas Binder, Beatrice Boccolari, Cheng Cheng"),
        (2, "University of Zurich"),
        (4, ""),
        (5, "Code and report"),
        (6, "github.com/swierlik/planet-replication"),
        (10, ""),
        (11, "References"),
        (12, ""),
    ])
    refs = shape(slide, 51).table
    for i, text in enumerate([
        "Hafner et al. (2019). Learning Latent Dynamics for Planning from Pixels. ICML.",
        "Tassa et al. (2018). DeepMind Control Suite. arXiv:1801.00690.",
        "Swierlikowski et al. (2026). [Re] Learning Latent Dynamics for Planning from Pixels. Course report.",
    ]):
        fill_cell(refs.cell(i, 1), text)

    POSTER.mkdir(exist_ok=True)
    prs.save(out)
    print("wrote", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default=str(REPORT / "uzh-scientific-poster-a0-en.potx"))
    parser.add_argument("--out", default=str(POSTER / "poster.pptx"))
    args = parser.parse_args()
    build(args.template, args.out)


if __name__ == "__main__":
    main()
