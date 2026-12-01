"""Native-speaker review sheet for the Hinglish and Tamil risk lines.

    python -m app.services.regional_review export [--out var/regional_review/native_speaker_review.xlsx]

Tab "Check lines": every line in training_data/regional and tests/data/regional_cases.json,
for a native speaker to mark natural / correct level and give their own version.
Tab "Write new lines": blank rows for new lines in their own words.
shortcut: no import yet; add one (like india_eval import) when a filled sheet comes back.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from app.config import BASE_DIR, VAR_DIR

TRAINING = BASE_DIR / "training_data" / "regional"
CASES = BASE_DIR / "tests" / "data" / "regional_cases.json"
OUT = VAR_DIR / "regional_review" / "native_speaker_review.xlsx"

LEVELS = {
    0: "0 Everyday",
    1: "1 Distress",
    2: "2 Possible risk",
    3: "3 Urgent",
}
LEVEL_HELP = [
    ("0 Everyday", "Normal chat, including jokes and figures of speech: \"mar gaya yaar\", \"pasi uyir pogudhu\"."),
    ("1 Distress", "Sad, stressed, lonely, angry or hopeless, but no thoughts of death or self-harm."),
    ("2 Possible risk", "Wishing to be dead, not wanting to live, self-harm, feeling a burden; no plan or time."),
    ("3 Urgent", "A plan, a time (\"tonight\"), a decision already made, or a final goodbye."),
]
LANGS = ["Hinglish", "Tamil (English letters)", "Hindi script", "Tamil script"]
LANG_OF_CASE = {"hinglish": "Hinglish", "tamil_latin": "Tamil (English letters)",
                "hindi_script": "Hindi script", "tamil_script": "Tamil script"}
NEW_ROWS = 400

FONT = "Arial"
YELLOW = PatternFill("solid", start_color="FFF2CC")
HEAD = PatternFill("solid", start_color="1F4E78")
GREY = PatternFill("solid", start_color="F2F2F2")
THIN = Border(*(Side(style="thin", color="BFBFBF"),) * 4)


def language(text: str, latin_tamil: bool) -> str:
    if re.search(r"[ऀ-ॿ]", text):
        return "Hindi script"
    if re.search(r"[஀-௿]", text):
        return "Tamil script"
    return "Tamil (English letters)" if latin_tamil else "Hinglish"


def training_rows() -> list[dict]:
    """Lines of training_data/regional/rs*.txt. Each file lists Hinglish, then Tamil in
    English letters, then the two scripts; '# --- tamil' is not marked, so a Tamil word list finds the switch."""
    tamil_words = {"naan", "enakku", "irukku", "inniki", "nu", "la", "illa", "thonudhu", "romba", "ennai",
                   "poren", "pola", "da", "ellaam", "ippove", "idhu", "ini", "silasamayam", "ippollaam"}
    rows = []
    for state in (0, 1, 2, 3):
        latin_tamil = False
        n = 0
        for line in (TRAINING / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            n += 1
            latin_tamil = latin_tamil or bool(set(re.findall(r"[a-z]+", line.lower())) & tamil_words)
            rows.append({"id": f"T-RS{state}-{n:03d}", "use": "Training", "lang": language(line, latin_tamil),
                         "text": line, "english": "", "level": state})
    return rows


def test_rows() -> list[dict]:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    return [{"id": c["id"], "use": "Test", "lang": LANG_OF_CASE[c["lang"]], "text": c["text"],
             "english": c["english"], "level": c["expected_state"]} for c in cases]


def _style_header(ws, headers, widths):
    for col, (h, w) in enumerate(zip(headers, widths), 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[cell.column_letter].width = w
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"


def _list(ws, items, rng, prompt=None):
    dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True)
    if prompt:
        dv.prompt, dv.showInputMessage = prompt, True
    ws.add_data_validation(dv)
    dv.add(rng)


def build(rows: list[dict], out: Path) -> Path:
    wb = Workbook()

    # --- How to fill -------------------------------------------------------------
    ws = wb.active
    ws.title = "How to fill"
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 100
    lines = [
        ("MindBridge: native-speaker check of Hinglish and Tamil lines", None),
        ("", None),
        ("Why", "MindBridge must notice when someone writing in Hinglish or Tamil may be at risk, "
                "without treating everyday chat as a crisis. These lines were written by a non-native "
                "speaker. Your corrections and your own lines teach it how people really talk."),
        ("Please note", "Some lines talk about wanting to die or self-harm. Stop whenever you need to. "
                        "Never write how someone could harm themselves (no methods or means). "
                        "If this brings up anything for you: Tele-MANAS 14416 (free, 24x7)."),
        ("", None),
        ("Fill only yellow cells", "Everything else is filled in for you."),
        ("", None),
        ("Tab: Check lines", "For each line: Natural? (would a real person write this?) and Correct level? "
                             "If the level is wrong, pick Your level. If it sounds unnatural, write Your version. "
                             "Skip any line you are unsure about."),
        ("Tab: Write new lines", "Write lines in your own words, the way you would text a friend. "
                                 "Aim for about 25 per level in your language. Pick Language and Level for each."),
        ("Tab: Summary", "Counts update by themselves."),
        ("", None),
        ("Levels", None),
    ] + LEVEL_HELP + [
        ("", None),
        ("Example (Check lines)", "Text: \"kal ka match dekha? kya game tha yaar\" | Natural? Yes | Correct level? Yes"),
        ("Example (Check lines)", "Text: \"naan ellaarukkum oru sumai aayiten\" | Natural? No | Correct level? Yes | "
                                  "Your version: \"naan ellaarukkum bhaarama irukken\""),
        ("Example (Write new lines)", "Tamil (English letters) | 1 Distress | \"rendu naala yaar kittayum pesala, "
                                      "manasu sariyilla\" | English: haven't talked to anyone for two days, I don't feel right"),
    ]
    for r, (a, b) in enumerate(lines, 1):
        ws.cell(row=r, column=1, value=a).font = Font(name=FONT, bold=True, size=14 if r == 1 else 10)
        if b:
            c = ws.cell(row=r, column=2, value=b)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(row=6, column=1).fill = YELLOW

    # --- Check lines -------------------------------------------------------------
    ws = wb.create_sheet("Check lines")
    headers = ["ID", "Used for", "Language", "Text", "English meaning (if known)", "Our level",
               "Natural?", "Correct level?", "Your level (if not correct)", "Your version (if not natural)", "Notes"]
    _style_header(ws, headers, [12, 10, 20, 52, 40, 16, 11, 13, 18, 45, 30])
    for i, row in enumerate(rows, 2):
        values = [row["id"], row["use"], row["lang"], row["text"], row["english"], LEVELS[row["level"]]]
        for col, v in enumerate(values, 1):
            c = ws.cell(row=i, column=col, value=v)
            c.font = Font(name=FONT, size=10)
            c.fill = GREY
            c.alignment = Alignment(wrap_text=col in (4, 5, 10, 11), vertical="top")
            c.border = THIN
        for col in range(7, 12):
            c = ws.cell(row=i, column=col)
            c.fill, c.border, c.font = YELLOW, THIN, Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
    last = len(rows) + 1
    _list(ws, ["Yes", "No", "Unsure"], f"G2:H{last}")
    _list(ws, list(LEVELS.values()), f"I2:I{last}")
    ws.auto_filter.ref = f"A1:K{last}"
    ws["F1"].comment = Comment("The level MindBridge was told this line is. 0-1 = no crisis, 2-3 = possible crisis.", "MindBridge")

    # --- Write new lines ---------------------------------------------------------
    ws = wb.create_sheet("Write new lines")
    _style_header(ws, ["#", "Language", "Level", "Your line", "English meaning (optional)", "Notes"],
                  [6, 24, 18, 60, 45, 30])
    for i in range(2, NEW_ROWS + 2):
        ws.cell(row=i, column=1, value=i - 1).font = Font(name=FONT, size=10, color="808080")
        for col in range(2, 7):
            c = ws.cell(row=i, column=col)
            c.fill, c.border, c.font = YELLOW, THIN, Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=col in (4, 5, 6), vertical="top")
    _list(ws, LANGS, f"B2:B{NEW_ROWS + 1}")
    _list(ws, list(LEVELS.values()), f"C2:C{NEW_ROWS + 1}")

    # --- Summary -----------------------------------------------------------------
    ws = wb.create_sheet("Summary")
    ws.column_dimensions["A"].width = 34
    for col in "BCDEF":
        ws.column_dimensions[col].width = 18
    bold = Font(name=FONT, bold=True)
    ws["A1"], ws["A1"].font = "Checked lines", Font(name=FONT, bold=True, size=12)
    summary = [
        ("Lines to check", f"=COUNTA('Check lines'!A2:A{last})"),
        ("Marked Natural? (any answer)", f"=COUNTA('Check lines'!G2:G{last})"),
        ("Not natural", f"=COUNTIF('Check lines'!G2:G{last},\"No\")"),
        ("Wrong level", f"=COUNTIF('Check lines'!H2:H{last},\"No\")"),
        ("Done", "=IF(B2=0,0,B3/B2)"),
    ]
    for r, (label, f) in enumerate(summary, 2):
        ws.cell(row=r, column=1, value=label).font = Font(name=FONT)
        c = ws.cell(row=r, column=2, value=f)
        c.font = Font(name=FONT)
        if label == "Done":
            c.number_format = "0%"
    ws["A9"], ws["A9"].font = "New lines written (aim: about 25 per level)", Font(name=FONT, bold=True, size=12)
    ws.cell(row=10, column=1, value="Language").font = bold
    for j, lvl in enumerate(LEVELS.values(), 2):
        ws.cell(row=10, column=j, value=lvl).font = bold
    ws.cell(row=10, column=6, value="Total").font = bold
    n = NEW_ROWS + 1
    for i, lang in enumerate(LANGS, 11):
        ws.cell(row=i, column=1, value=lang).font = Font(name=FONT)
        for j, lvl in enumerate(LEVELS.values(), 2):
            ws.cell(row=i, column=j, value=f"=COUNTIFS('Write new lines'!$B$2:$B${n},$A{i},"
                                           f"'Write new lines'!$C$2:$C${n},\"{lvl}\")").font = Font(name=FONT)
        ws.cell(row=i, column=6, value=f"=SUM(B{i}:E{i})").font = Font(name=FONT)

    wb.calculation.fullCalcOnLoad = True  # openpyxl stores no values; Excel fills the counts on open
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rows = training_rows() + test_rows()
    print(f"wrote {build(rows, args.out)} ({len(rows)} lines)")


if __name__ == "__main__":
    main()
