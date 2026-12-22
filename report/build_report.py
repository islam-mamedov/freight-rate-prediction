"""Build report/report.pdf from the saved results.

    python report/build_report.py

Backtest and stress-test tables are read from results/, so they cannot drift from the code.
"""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, ListFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WIDTH = A4[0] - 40 * mm
INK, MUTED, ACCENT, LINE = (colors.HexColor(c) for c in ("#1f2a2e", "#5f6b70", "#064A56", "#d3dcde"))

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.8, leading=14, textColor=INK, spaceAfter=6, alignment=TA_LEFT)
TITLE = ParagraphStyle("title", BODY, fontName="Helvetica-Bold", fontSize=20, leading=25, spaceAfter=2)
SUB = ParagraphStyle("sub", BODY, textColor=MUTED, spaceAfter=10)
H = ParagraphStyle("h", BODY, fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=ACCENT, spaceBefore=10, spaceAfter=5, keepWithNext=1)
NOTE = ParagraphStyle("note", BODY, fontSize=8.5, leading=11.5, textColor=MUTED)
CELL = ParagraphStyle("cell", BODY, fontSize=8.8, leading=11.5, spaceAfter=0)
HEAD = ParagraphStyle("head", CELL, fontName="Helvetica-Bold", textColor=ACCENT)


def text(value):
    return Paragraph(value, BODY)


def bullets(*items):
    return ListFlowable([Paragraph(item, ParagraphStyle("li", BODY, spaceAfter=3)) for item in items], bulletType="bullet", start="•", leftIndent=12, spaceAfter=6)


def table(header, rows, widths, bold=None):
    cells = [[Paragraph(str(c), HEAD) for c in header]]
    for i, row in enumerate(rows):
        cells.append([Paragraph(f"<b>{c}</b>" if i == bold else str(c), CELL) for c in row])
    total = sum(widths)
    out = Table(cells, colWidths=[WIDTH * w / total for w in widths], repeatRows=1)
    out.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.9, ACCENT), ("LINEBELOW", (0, 1), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
    return KeepTogether([out, Spacer(1, 7)])


def figure(path, caption, scale=1.0, parts=False):
    w, h = ImageReader(str(path)).getSize()
    flow = [Image(str(path), width=WIDTH * scale, height=WIDTH * scale * h / w), Paragraph(caption, NOTE)]
    return flow if parts else KeepTogether(flow)


def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, str(doc.page))


def build():
    scores = pd.read_csv(RESULTS / "backtest.csv")
    average = scores.groupby("model").mean(numeric_only=True)
    final = average.loc["Structural"]
    expected = pd.read_csv(RESULTS / "expected_score.csv").set_index("if the truth is")
    cities = pd.read_csv(RESULTS / "new_cities.csv").groupby("method")["mape"].mean()
    ramp = pd.read_csv(RESULTS / "ramp_check.csv")
    december = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")["predicted_rate"]
    holds, no_ramp = expected.loc["The model's assumptions hold"], expected.loc["December has no quarter-end ramp"]

    names = {"Median rate per mile": "Median rate per mile", "LightGBM + quote_signal": "LightGBM with quote_signal", "LightGBM": "LightGBM", "CatBoost": "CatBoost",
             "Structural, no market shifts": "Structural, no market shifts", "Structural": "Structural (final)", "Structural + LightGBM": "Structural + LightGBM", "Structural + CatBoost": "Structural + CatBoost"}
    wide = scores.pivot(index="model", columns="first_test_month", values="mape")
    model_rows = [[label, *(f"{v:.2f}" for v in wide.loc[key]), f"{wide.loc[key].mean():.2f}"] for key, label in names.items()]
    ramp_rows = [[r["test"].replace("06-21 to month end", "June 21-30").replace("09-21 to month end", "September 21-30"), r["ramp learned from"] if r["model"] == "with ramp" else "-", r["model"].replace("ramp", "climb").capitalize(),
                  *(f"{r[e]:+.1f}%" for e in ("Dry Van", "Reefer", "Flatbed"))] for _, r in ramp.iterrows()]

    story = [
        Paragraph("Freight rate prediction", TITLE),
        Paragraph("Machine Learning Engineer assessment · Islam Mamedov", SUB),
        Paragraph("Summary", H),
        text(f"The final model averages <b>{final['mape']:.2f}% error (MAPE)</b> across six backtests, each trained on the past and tested on the next two months. "
             f"That is for loads with correct labels. About 1.4% of the training rates are corrupted; with such rows left in the tests, the error is <b>{final['mape_all_rows']:.1f}%</b>, and no model can predict them."),
        text(f"For November and December I expect about <b>{holds['overall']:.1f}%</b> on correct labels if December prices climb as they did in March, June and September, "
             f"and about <b>{no_ramp['overall']:.1f}%</b> if they do not. That climb is the main assumption in the forecast."),
        Paragraph("1. What the data shows", H),
        table(["Issue", "Training", "Validation", "What I did"], [
            ["Corrupted rates (under 0.5x or over 2x similar loads; normal ones are within about 20%)", "677 (1.4%)", "Unknown", "Removed from training; tests scored with and without them"],
            ["Negative weight", "292", "145", "Used the absolute value: sizes match normal weights"],
            ["Missing weight", "300", "165", "Filled with a typical weight, plus a flag"],
            ["Missing market_index", "374", "249", "Filled with that day's average"],
            ["Cities not in training", "-", "8 cities, 1,447 loads", "Priced from neighbouring cities"],
        ], [36, 14, 18, 34]),
        text("<b>quote_signal is not used.</b> In some months it almost equals the rate per mile. In others it is reversed, and in August it is noise. "
             "Its link to a rate estimated from distance, lane, equipment and weight can be measured without labels, and in November and December that link is zero. A model that trusts it looks good on a random split and fails on the real task."),
        figure(ROOT / "eda/figures/quote_signal_by_month.png", "Correlation of quote_signal with an estimated rate per mile, by month.", 0.82),
        text("<b>Prices follow a clear pattern over time:</b> a steady rise of about 0.6% a month, a response to the market index, and a climb through each quarter-end month that resets on the 1st. "
             "By month end the climb reaches about 3% for Dry Van, 5% for Reefer and 8% for Flatbed."),
        figure(ROOT / "eda/figures/daily_price_level.png", "Each line is relative to that equipment type's own January average.", 0.92),
        Paragraph("2. How I split and validated the data", H),
        text("The task is to predict two future months, so every test does the same. I used six rolling splits: train on January to March and test on April-May, then add one month at a time, ending with January to August and September-October. "
             "I did not use a random split. It mixes future loads into training and makes the score look better than it is."),
        bullets("Corrupted labels are detected from training rows only. Test labels are used only for scoring.",
                "The model reads features from the period it predicts, such as each day's average market index, because the validation file provides them. It never reads test-period rates.",
                f"New cities are tested separately by hiding eight cities at a time. Loads touching a hidden city have {cities['Hidden city priced from neighbours']:.2f}% error when it is priced from neighbours, against {cities['Hidden city priced at the average city']:.2f}% at the average city.",
                "I chose features on these same six splits and kept no untouched hold-out. Random noise puts the best possible score near 1.18%, so this can flatter the result by about 0.04 points at most."),
        Paragraph("3. Model and results", H),
        text("The final model is one penalised regression on the logarithm of the rate. It adds up distance and weight curves, equipment, city, lane, market index (stronger on long hauls), market shifts, a steady trend and the quarter-end climb. "
             "City effects borrow from nearby cities, and lanes with few loads are pulled towards zero."),
        table(["Error (MAPE, %) by test period", "Apr-May", "May-Jun", "Jun-Jul", "Jul-Aug", "Aug-Sep", "Sep-Oct", "Average"], model_rows, [34, 10, 10, 10, 10, 10, 10, 11], bold=5),
        text(f"Other averages for the final model: MAE ${final['mae']:.0f}, RMSE ${final['rmse']:.0f}, median error {final['median_ape']:.2f}%. With corrupted test labels left in: MAE ${final['mae_all_rows']:.0f}, RMSE ${final['rmse_all_rows']:.0f}."),
        bullets("<b>Why a regression.</b> Tree models cannot extend a trend, or apply a quarter-end climb to a month they have not seen. The regression can, and each effect can be read and checked.",
                "<b>Why no boosting.</b> Boosting on top of the regression adds nothing on average. The LightGBM and CatBoost baselines are not tuned, so the gap to them alone is somewhat overstated.",
                "<b>Market shifts.</b> The market index jumped on April 16, July 25 and October 3, and prices moved with it. Learning the effect from April alone cut the July-August error from "
                f"{wide.loc['Structural, no market shifts', 7]:.2f}% to {wide.loc['Structural', 7]:.2f}%."),
        Paragraph("4. How far to trust the November-December forecast", H),
        text("The quarter-end climb was tested on quarters the model had not seen. The table shows average over- or under-pricing in the last ten days:"),
        table(["Tested on", "Climb learned from", "Model", "Dry Van", "Reefer", "Flatbed"], ramp_rows, [18, 20, 16, 11, 11, 11]),
        text("What cannot be tested is whether December behaves the same way. The data also contains no Thanksgiving or Christmas. This is the score I would expect on correct labels in each case:"),
        table(["If the truth is", "Overall", "November", "December"], [[k.replace("ramp", "climb"), *(f"{v:.1f}%" for v in row)] for k, row in expected.iterrows()], [44, 14, 14, 14]),
        KeepTogether([
            Paragraph("5. December prediction chart", H),
            text(f"Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. The prediction goes from ${december.iloc[0]:,.0f} on December 1 to ${december.iloc[-1]:,.0f} on December 31. The weekly wave comes from the market index; the climb comes from the quarter-end effect and the trend. "
                 "The chart file has no market index, so each day uses that date's average from the validation file."),
            *figure(ROOT / "scorer_results/candidate_december.png", "Chart produced by the provided score.py.", parts=True),
        ]),
    ]
    SimpleDocTemplate(str(ROOT / "report/report.pdf"), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                      title="Freight rate prediction", author="Islam Mamedov", invariant=1).build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build()
    print("report/report.pdf written")
