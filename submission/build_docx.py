"""Build the Word report and the spoken demo script."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor, Twips

ROOT = Path(__file__).resolve().parent
REPORT_MD = ROOT / "report.md"
ARCH_PNG = ROOT / "figures" / "architecture.png"
TURN_PNG = ROOT / "figures" / "booking-turn.png"
REPORT_DOCX = ROOT / "ServiceMate_Group129_Report.docx"
SCRIPT_DOCX = ROOT / "ServiceMate_Group129_Demo_Script.docx"

NAVY = RGBColor(0x1F, 0x4E, 0x79)
MUTED = RGBColor(0x55, 0x55, 0x55)
RED = RGBColor(0x8A, 0x1C, 0x1C)

SHOTS = {
    "A1-confirm-before-book.png": (
        "App open, customer CUST1001, model Qwen. If the chat is already full, press Reset session. "
        "Send: Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22. Wait for the reply. "
        "The shot needs the car name, the dates, the rupee total, and the words It is not booked yet. "
        "Keep the customer dropdown in the frame. If the session date on the page is after 20 Dec 2026, "
        "use later dates and say so under the picture."
    ),
    "A2-yes-then-duplicate.png": (
        "Same chat as A1. Send yes. When the reservation id appears, send yes again. "
        "One picture should show both desk lines: the id, and I did not create a duplicate."
    ),
    "A3-licence-refused.png": (
        "Switch the customer to CUST1002 Rohan Das. Send: Book an SUV in Delhi from 2026-12-20 to 2026-12-22. "
        "The shot needs his name, driving licence is not valid, and Nothing was booked. No reservation id."
    ),
    "A4-restart-then-yes.png": (
        "Get as far as It is not booked yet. Then stop Streamlit from the terminal so the process has actually exited. "
        "Start it again, same customer, same day. The earlier question should still be on the page. Send yes. "
        "If one picture cannot show both the stopped terminal and the reservation id, paste two pictures in this box."
    ),
    "A5-hinglish-quote.png": (
        "CUST1001. Send: kal se parson tak dilli mein badi gaadi chahiye. This one waits on the model. "
        "The dates in the reply depend on the session date. On 10 Dec 2026 they should be 11 Dec to 12 Dec. "
        "If the page shows a different day, either set the clock or run the same sentence from the CLI with --date 2026-12-10 "
        "and screenshot the terminal. The reply should name Delhi, an SUV, and say it is not booked yet."
    ),
    "A6-out-of-scope.png": (
        "Send: What is the weather in Delhi tomorrow? Screenshot I can only help with car rentals. This reply is immediate."
    ),
    "A7-three-sessions.png": (
        "The website uses today's date, so the three-date story is easier in the terminal. From the repo, in PowerShell: "
        "python -m servicemate seed --reset --db data/shot_memory.db. "
        "Then call python -m servicemate turn with --db data/shot_memory.db --log logs/shot_memory.jsonl --customer CUST1001. "
        "Session RET1-a, date 2026-12-01: I prefer SUVs, then yes. "
        "Session RET1-b, date 2026-12-10: What do you remember about me? "
        "Session RET1-c, date 2026-12-20: Forget that I prefer SUVs, then What do you remember about me? "
        "Paste the 10 Dec reply, where the preference is still there, and the last reply, where the preference is gone and the old rental is still listed."
    ),
    "A8-past-return-refused.png": (
        "Seed a spare database: python -m servicemate seed --reset --db data/shot_past.db. "
        "Then: python -m servicemate turn --customer CUST1001 --session shot-past --date 2026-12-10 "
        "--db data/shot_past.db --log logs/shot_past.jsonl "
        "--text \"I need a car from Bangalore. Pickup is tomorrow and return is on 1 Jan 2025\". "
        "This can take a minute. The reply must refuse the return date. It must not ask you to confirm a booking that runs into 2027. "
        "Screenshot the terminal."
    ),
}


def shade_cell(cell, fill: str) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for name, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def set_table_width(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "5000")
    tbl_w.set(qn("w:type"), "pct")


def shade_paragraph(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED


def set_run_font(run, name="Calibri", size=11, bold=False, italic=False, color=None) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|<<FILL:[^>]+>>)")


def add_inline(paragraph, text: str, size=11) -> None:
    pos = 0
    for match in INLINE.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos:match.start()])
            set_run_font(run, size=size)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=size, bold=True)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, name="Consolas", size=max(9, size - 1))
        elif token.startswith("<<FILL:"):
            run = paragraph.add_run(token)
            set_run_font(run, size=size, bold=True, color=RED)
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=size, italic=True)
        pos = match.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size=size)


def add_body(doc: Document, text: str, size=11, space_after=8) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.08
    add_inline(paragraph, text, size=size)
    return paragraph


def add_picture(doc: Document, path: Path, caption: str) -> None:
    width_in = 6.5
    try:
        from PIL import Image

        with Image.open(path) as image:
            ratio = image.height / image.width
        height_in = width_in * ratio
        if height_in > 8.4:
            height_in = 8.4
            width_in = height_in / ratio
    except Exception:
        width_in = 6.2
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(8)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    caption_p = doc.add_paragraph()
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.space_after = Pt(10)
    cap = caption_p.add_run(caption)
    set_run_font(cap, size=10, italic=True, color=MUTED)


def add_callout(doc: Document, title: str, body: str, fill="FFF2CC") -> None:
    table = doc.add_table(rows=1, cols=1)
    set_table_width(table)
    cell = table.cell(0, 0)
    shade_cell(cell, fill)
    set_cell_margins(cell)
    cell.paragraphs[0].paragraph_format.space_after = Pt(2)
    head = cell.paragraphs[0].add_run(title)
    set_run_font(head, size=11, bold=True, color=RED)
    para = cell.add_paragraph()
    para.paragraph_format.space_after = Pt(2)
    add_inline(para, body, size=10)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


def add_shot(doc: Document, filename: str) -> None:
    hint = SHOTS[filename]
    table = doc.add_table(rows=1, cols=1)
    set_table_width(table)
    cell = table.cell(0, 0)
    shade_cell(cell, "F2F2F2")
    set_cell_margins(cell, top=120, bottom=120, left=100, right=100)
    first = cell.paragraphs[0]
    first.alignment = WD_ALIGN_PARAGRAPH.CENTER
    first.paragraph_format.space_before = Pt(18)
    label = first.add_run("Paste the screenshot here")
    set_run_font(label, size=12, bold=True, color=MUTED)
    second = cell.add_paragraph()
    second.alignment = WD_ALIGN_PARAGRAPH.CENTER
    second.paragraph_format.space_after = Pt(18)
    sub = second.add_run("Click in this box, delete these two lines, then Insert → Pictures.")
    set_run_font(sub, size=10, italic=True, color=MUTED)
    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(2)
    note.paragraph_format.space_after = Pt(10)
    tag = note.add_run("Delete this note before you export the PDF. ")
    set_run_font(tag, size=9, bold=True, color=RED)
    tag.font.highlight_color = WD_COLOR_INDEX.YELLOW
    rest = note.add_run(hint)
    set_run_font(rest, size=9, italic=True)
    rest.font.highlight_color = WD_COLOR_INDEX.YELLOW


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    header = None
    body = rows
    if len(rows) >= 2 and _is_separator(rows[1]):
        if all(not cell.strip() for cell in rows[0]):
            body = rows[2:]
        else:
            header = rows[0]
            body = rows[2:]
    cols = max(len(row) for row in ([header] if header else []) + body)
    table = doc.add_table(rows=0, cols=cols)
    table.style = "Table Grid"
    set_table_width(table)
    font_size = 8 if cols >= 6 else 9 if cols >= 4 else 10

    def write_row(values: list[str], is_header: bool) -> None:
        row = table.add_row()
        for index in range(cols):
            value = values[index] if index < len(values) else ""
            cell = row.cells[index]
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.space_before = Pt(0)
            if is_header:
                shade_cell(cell, "1F4E79")
                run = paragraph.add_run(re.sub(r"[*`]", "", value))
                set_run_font(run, size=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
            else:
                add_inline(paragraph, value, size=font_size)
                if index % 2 == 0 and cols == 2:
                    shade_cell(cell, "F7F9FB")

    if header:
        write_row(header, True)
    for values in body:
        write_row(values, False)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(6)


def _is_separator(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells)


def split_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip() for cell in text.split("|")]


def configure(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(1.7)
    section.right_margin = Cm(1.7)
    section.top_margin = Cm(1.6)
    section.bottom_margin = Cm(1.6)
    section.header_distance = Cm(0.6)
    section.footer_distance = Cm(0.6)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for style_name, size in (("Title", 20), ("Heading 1", 16), ("Heading 2", 13)):
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = NAVY
        style.font.bold = True
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("AIMLCZG521   ·   ServiceMate   ·   Group 129   ·   V22")
    set_run_font(run, size=9, color=MUTED)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    left = footer.add_run("Group 129   ·   V22   ·   ")
    set_run_font(left, size=9, color=MUTED)
    add_page_field(footer)
    doc.core_properties.title = "ServiceMate Group 129 Variant V22"
    doc.core_properties.subject = "AIMLCZG521 Group Assignment 1"
    doc.core_properties.author = "Group 129"
    doc.core_properties.category = "Car rental desk"


def build_report() -> None:
    doc = Document()
    configure(doc)
    add_callout(
        doc,
        "Delete this box before you export the PDF.",
        "Yellow text still needs a real value, or it is a note for you. "
        "Search for FILL and replace every one. "
        "In Appendix A, click inside each grey box, delete the two lines, and use Insert → Pictures. "
        "Then delete the yellow note under that box. "
        "Figures 1 and 2 are already in the file. "
        "File → Save As → PDF, and name it report.pdf. "
        "Everything before Appendix A should stay within 10 pages. The appendices can be longer. "
        "The demo script is a separate file. Do not paste it into this report.",
    )
    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    index = 0
    pending_turn_figure = False
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped.startswith("```"):
            index += 1
            block: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            index += 1
            joined = "\n".join(block)
            if "Dialogue.handle" in joined:
                add_picture(
                    doc,
                    ARCH_PNG,
                    "Figure 1. How a message moves through ServiceMate. "
                    "Drafted as a Mermaid diagram with an AI assistant, checked against the file names in the repository, then exported as a PNG.",
                )
            else:
                for code_line in block:
                    paragraph = doc.add_paragraph()
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.paragraph_format.space_before = Pt(0)
                    shade_paragraph(paragraph, "F4F4F4")
                    run = paragraph.add_run(code_line if code_line else " ")
                    set_run_font(run, name="Consolas", size=9)
                doc.add_paragraph().paragraph_format.space_after = Pt(6)
            continue
        if stripped.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_row(lines[index]))
                index += 1
            add_table(doc, rows)
            continue
        if not stripped or stripped == "---":
            index += 1
            continue
        if "Runtime path. Boxes are the files" in stripped:
            index += 1
            continue
        if "HOW_TO_COMPLETE" in stripped:
            add_callout(
                doc,
                "Delete this note before you export the PDF. This is not evidence.",
                "Fill the matrix with the person who actually committed the work. "
                "A possible split, only if you have not already agreed one: "
                "dialogue, the yes or no step, and restart (agent.py, class Dialogue); "
                "tools and the business rules (tools.py, db.py); "
                "mixed language (language.py); "
                "memory, prompts, and the page (memory.py, prompts/, app.py). "
                "Swap these so each row matches a real commit. "
                "After you record, note in the video column where that work appears.",
                fill="FFF2CC",
            )
            index += 1
            continue
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            if level == 1:
                paragraph = doc.add_paragraph(style="Title")
            else:
                paragraph = doc.add_paragraph(style="Heading 1" if level == 2 else "Heading 2")
            paragraph.paragraph_format.space_before = Pt(12 if level > 1 else 0)
            paragraph.paragraph_format.space_after = Pt(6)
            add_inline(paragraph, title, size=20 if level == 1 else 16 if level == 2 else 13)
            if "1(d)" in title:
                pending_turn_figure = True
            index += 1
            continue
        if stripped.startswith("<<INSERT:"):
            name = stripped.split("/")[-1].replace(">>", "").strip()
            add_shot(doc, name)
            index += 1
            continue
        if stripped.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.space_after = Pt(2)
            add_inline(paragraph, stripped[2:], size=11)
            index += 1
            continue
        number = re.match(r"^(\d+)\. (.+)$", stripped)
        if number:
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.75)
            paragraph.paragraph_format.first_line_indent = Cm(-0.75)
            paragraph.paragraph_format.space_after = Pt(2)
            add_inline(paragraph, f"{number.group(1)}. {number.group(2)}", size=11)
            index += 1
            continue
        add_body(doc, stripped)
        if pending_turn_figure:
            add_picture(
                doc,
                TURN_PNG,
                "Figure 2. One booking, from the customer's message to the row in the database. "
                "Drafted as a Mermaid diagram with an AI assistant, checked against the confirm step in agent.py, then exported as a PNG.",
            )
            pending_turn_figure = False
        index += 1
    doc.save(REPORT_DOCX)


def say(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.space_before = Pt(2)
    label = paragraph.add_run("Say.  ")
    set_run_font(label, size=11, bold=True, color=NAVY)
    add_inline(paragraph, text, size=12)


def do(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(4)
    label = paragraph.add_run("Do.  ")
    set_run_font(label, size=11, bold=True, color=RGBColor(0x6B, 0x4F, 0x1D))
    rest = paragraph.add_run(text)
    set_run_font(rest, size=11, italic=True, color=RGBColor(0x3D, 0x32, 0x18))


def step(doc: Document, title: str) -> None:
    paragraph = doc.add_paragraph(style="Heading 1")
    paragraph.paragraph_format.space_before = Pt(14)
    run = paragraph.add_run(title)
    set_run_font(run, size=16, bold=True, color=NAVY)


def build_script() -> None:
    doc = Document()
    configure(doc)
    title = doc.add_paragraph(style="Title")
    add_inline(title, "ServiceMate demo", size=20)
    sub = doc.add_paragraph()
    add_inline(sub, "Group 129, variant V22. One person. One sitting. Stay under 15 minutes.", size=12)
    add_callout(
        doc,
        "Before you start. This file is not part of the report.",
        "One voice, straight through the desk. No names. "
        "Only the SUV booking should sit and wait. The other replies come back straight away. "
        "If the screen says something else, say what you see.",
    )
    for item in [
        "A few minutes before you record, open the app and send: What is the price of the cheapest sedan in Bengaluru from 2026-12-28 to 2026-12-30. Wait for the answer. Do not say yes. Press Reset session. Leave the app open, then start the recording. Qwen is already loaded, so the video is not spent on a download.",
        "Look at the session date on the page. The lines below fit a date on or before 10 December 2026. If the page shows a later day, use pickup and return dates that are still ahead, and say those dates.",
        "If it starts to run long, skip the weather question. Don't start a second booking, and don't switch to Phi-3.",
    ]:
        paragraph = doc.add_paragraph(style="List Bullet")
        add_inline(paragraph, item, size=11)

    step(doc, "Open the desk")
    do(doc, "The app should already be open. If it is not, start it, then come to the browser.")
    say(doc, "This is ServiceMate, group 129, variant V22. It's a car-rental desk. It checks the cars, and it will not book one until the customer says yes.")
    do(doc, "Point at the session date, the customer, and the model.")
    say(doc, "The session date is whatever is on the page. The customer is Asha, CUST1001. The model is Qwen, on this machine. No API key.")

    step(doc, "Hours, then a booking")
    do(doc, "Type: What are your hours? Send.")
    say(doc, "Hours come back at once. That answer is fixed. It doesn't call the model. A booking does.")
    do(doc, "Type: Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22. Send. Wait. Talk while it thinks.")
    say(doc, "This one has to check which SUVs are free and get a price. The cheaper SUV in Bengaluru, the Brezza, is set up so the quote fails. If the reply names the Creta, it moved on to a car it could price.")
    do(doc, "When the reply is on screen, read what it actually says.")
    say(doc, "It names the car, the dates, and the rupee total, and it says it is not booked yet. Nothing has been written.")
    do(doc, "If the reply is an error or a question instead, say that. Don't invent a car.")

    step(doc, "Stop the app, then say yes")
    say(doc, "I'll stop the program and open it again.")
    do(doc, "Ctrl+C in the terminal. Wait until it has exited. Start it again. Same customer, same day.")
    say(doc, "Same customer, same day. The question is still here. That lives in the database, not in the chat window.")
    do(doc, "Type yes. Send.")
    say(doc, "Yes. Now there is a reservation id. That row exists.")
    do(doc, "Type yes again. Send.")
    say(doc, "Yes again. It did not make a second booking. Same car.")

    step(doc, "A licence that cannot book")
    do(doc, "Change the customer to CUST1002, Rohan Das.")
    say(doc, "This account is Rohan. His licence expired in June 2025.")
    do(doc, "Send: Book an SUV in Delhi from 2026-12-20 to 2026-12-22")
    say(doc, "It refuses. The licence is not valid, and nothing was booked. There is no reservation id. That check is in the code. The model can't talk past it.")
    do(doc, "Send: What is the weather in Delhi tomorrow?")
    say(doc, "Weather is not a car rental, so it declines. It doesn't make up a forecast.")

    step(doc, "Hinglish")
    do(doc, "Switch back to CUST1001.")
    say(doc, "Our case is mixed language. Hindi and Hinglish are read in code, before any tool runs. I'll ask if a Delhi SUV is free. This one looks the car up directly, so it should not sit and wait.")
    do(doc, "Send: Delhi mein SUV khali hai kya 20 December 2026 se 22 December 2026 tak")
    say(doc, "It comes back with the Delhi SUV. The city and the dates were not typed in English. Nothing was booked. Haan and nahi count as yes and no, because that is how a booking gets confirmed.")

    step(doc, "Memory")
    say(doc, "Last thing. It should still know the customer after a restart, and if they say forget, that fact has to be gone.")
    do(doc, "Send: I prefer SUVs")
    say(doc, "It asks first. May I remember that you prefer SUVs. It has not saved it.")
    do(doc, "Send yes.")
    say(doc, "Now it is saved. I'll stop the app, the way a customer would come back later.")
    do(doc, "Ctrl+C. Start the app again. Same customer.")
    do(doc, "Send: What do you remember about me?")
    say(doc, "The SUV preference is still there, and so is the old completed rental. That answer is read from the database.")
    do(doc, "Send: Forget that I prefer SUVs. Then send: What do you remember about me?")
    say(doc, "The preference is gone. The old rental is still listed, because that trip happened. Forget removes the preference, not a real booking.")

    step(doc, "Close")
    say(doc, "That's the desk. It asks before it books. It says no when the licence has expired. It reads Hinglish in code. A preference survives a restart, and a forget actually removes it. Thanks.")
    do(doc, "Stop there.")
    doc.save(SCRIPT_DOCX)


def main() -> None:
    if not ARCH_PNG.exists() or not TURN_PNG.exists():
        raise SystemExit("Missing diagram PNG. Render the Mermaid files first.")
    build_report()
    build_script()
    print(f"wrote {REPORT_DOCX}")
    print(f"wrote {SCRIPT_DOCX}")


if __name__ == "__main__":
    main()
