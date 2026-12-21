"""Builds the sample corpus in corpus/: a small, deliberately messy pile of
documents for a made-up wind farm (Cedar Ridge Wind, turbine model T3-2.4).
Everything in it is invented. Needs reportlab and pillow (dev only):

    python tools/make_corpus.py

The mess is the point. What each file is there to exercise is listed in
the README under "The sample corpus".
"""
from __future__ import annotations

import io
import json
import shutil
import sys
from email.message import EmailMessage
from email.utils import format_datetime
from datetime import datetime, timezone, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus"

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=13)
H1 = ParagraphStyle("h1", parent=styles["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=styles["Heading3"], fontSize=11, spaceBefore=8, spaceAfter=3)
MONO = ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=9.5, leading=13)
TITLE = ParagraphStyle("title", parent=styles["Title"], fontSize=18)


def table(rows, widths=None, split_header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if split_header else 0)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9.5),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 9.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def pdf(path: Path, story, header: str, footer: str = "Page {n}"):
    """A PDF with the same header and footer on every page."""
    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(0.9 * inch, letter[1] - 0.55 * inch, header)
        canvas.drawRightString(letter[0] - 0.9 * inch, 0.5 * inch, footer.format(n=doc.page))
        canvas.drawString(0.9 * inch, 0.5 * inch, "Uncontrolled when printed")
        canvas.restoreState()
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=letter, topMargin=0.9 * inch, bottomMargin=0.9 * inch,
                      leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                      title=path.stem, author="Cedar Ridge Wind").build(
        story, onFirstPage=decorate, onLaterPages=decorate)


def P(text, style=BODY):
    return Paragraph(text, style)


# --------------------------------------------------------------------------
# Maintenance manual, revision C (current) and revision B (old)
# --------------------------------------------------------------------------

INTERVALS_C = [
    ["Task", "Interval", "Manual section"],
    ["Blade visual inspection", "6 months", "7.1"],
    ["Gearbox oil sample", "6 months", "5.3"],
    ["Gearbox oil change", "36 months", "5.4"],
    ["Yaw brake pad inspection", "12 months", "4.3"],
    ["Pitch bearing greasing", "6 months", "6.2"],
    ["Main shaft bearing greasing", "6 months", "5.6"],
    ["Generator bearing greasing", "12 months", "8.2"],
    ["Tower bolt torque check", "12 months", "9.1"],
    ["Fire extinguisher check", "12 months", "2.4"],
    ["Rescue kit inspection", "12 months", "2.5"],
    ["Lightning protection continuity test", "24 months", "7.4"],
    ["Anemometer calibration", "24 months", "10.1"],
    ["Hydraulic accumulator pre-charge check", "12 months", "6.5"],
    ["Slip ring cleaning", "12 months", "8.4"],
    ["Elevator (service lift) statutory inspection", "6 months", "2.7"],
]

TORQUE_C = [
    ["Fastener", "Size", "Torque (N·m)", "Thread treatment"],
    ["Yaw brake caliper bolt", "M20", "420", "MoS2 paste"],
    ["Yaw drive mounting bolt", "M24", "710", "Dry"],
    ["Tower flange bolt", "M36", "2800", "MoS2 paste"],
    ["Blade root bolt", "M30", "1250", "MoS2 paste"],
    ["Hub to main shaft bolt", "M36", "2600", "MoS2 paste"],
]


def manual_rev_c():
    s = [P("T3-2.4 Wind Turbine", TITLE), P("Maintenance Manual", TITLE), Spacer(1, 14),
         P("Document No: T3-MM"), P("Revision: C"), P("Effective: 2023-11-01"),
         P("Owner: Cedar Ridge Wind, Operations and Maintenance"), Spacer(1, 10),
         P("This revision replaces revision B. Values in revision B must not be used."), Spacer(1, 16),
         P("Contents", H2)]
    for line in ["1 Scope ........................................ 2", "2 Safety ....................................... 2",
                 "3 Inspection and service intervals ............. 2", "4 Yaw system ................................... 4",
                 "5 Gearbox ...................................... 5", "6 Pitch system ................................. 5"]:
        s.append(P(line, MONO))
    s += [PageBreak(),
          P("1 Scope", H1),
          P("This manual covers scheduled maintenance of the T3-2.4 turbines installed at Cedar Ridge "
            "(turbines T01 to T18). It does not cover blade repair, which is described in the blade main-<br/>"
            "tenance handbook supplied by the blade manufacturer."),
          P("2 Safety", H1),
          P("All work in the nacelle or hub requires the lockout and tagout procedure published on the "
            "site wiki. A minimum crew of two technicians is required for any work above the tower base "
            "plat-<br/>form. Wind limits for climbing and for hub entry are stated in the lockout procedure "
            "and are not repeated here."),
          P("3 Inspection and service intervals", H1),
          P("Table 3-1 lists the scheduled tasks. Intervals are counted from the date of the last "
            "completed task, not from the date it was due."),
          Spacer(1, 150),   # pushes the table so it breaks across the page
          table(INTERVALS_C, [3.1 * inch, 1.3 * inch, 1.4 * inch], split_header=False),
          P("Where a service bulletin gives a different interval for named turbines, the bulletin applies."),
          PageBreak(),
          P("4 Yaw system", H1),
          P("4.1 Description", H2),
          P("The nacelle is turned into the wind by four electric yaw drives acting on a slewing ring. "
            "Eight hydraulic brake calipers hold the nacelle when the drives are stopped."),
          P("4.2 Fastener torques", H2),
          P("Table 4-1 gives the tightening torques. Tighten in a cross pattern in two passes, the first "
            "at 50 percent of the final value."),
          table(TORQUE_C, [2.3 * inch, 0.8 * inch, 1.2 * inch, 1.5 * inch]),
          P("4.3 Brake pads", H2),
          P("Measure pad thickness at every yaw brake inspection. Replace the pad set when any pad is "
            "below the minimum thickness of 6 mm. New pads are 19 mm."),
          PageBreak(),
          P("5 Gearbox", H1),
          P("5.1 Oil", H2),
          P("Use only ISO VG 320 synthetic (PAO) gear oil. The fill capacity is 310 litres. Do not mix "
            "with mineral oil."),
          P("5.2 Temperature limits", H2),
          P("The controller raises a warning when the gearbox oil sump temperature reaches 80 °C and "
            "shuts the turbine down at 90 °C. Sustained operation above 75 °C at rated power should be "
            "investi-<br/>gated at the next visit."),
          P("5.3 Oil sampling", H2),
          P("Take the sample from the sampling valve with the oil warm. The cleanliness target is ISO "
            "4406 code 16/14/11 or better."),
          P("6 Pitch system", H1),
          P("6.2 Pitch bearing greasing", H2),
          P("Apply 0.8 kg of lithium-complex NLGI 2 grease to each pitch bearing at every service, "
            "pitching the blade slowly through its full range while greasing."),
          ]
    pdf(OUT / "manuals" / "T3-maintenance-manual-rev-C.pdf", s,
        "CEDAR RIDGE WIND  |  T3-2.4 Maintenance Manual  |  T3-MM Rev C", "Page {n} of 5")


def manual_rev_b():
    intervals = [r[:] for r in INTERVALS_C[:9]]
    intervals[3][1] = "48 months"
    torque = [r[:] for r in TORQUE_C]
    torque[1][2] = "400"
    s = [P("T3-2.4 Wind Turbine", TITLE), P("Maintenance Manual", TITLE), Spacer(1, 14),
         P("Document No: T3-MM"), P("Revision: B"), P("Effective: 2021-05-01"),
         P("Owner: Cedar Ridge Wind, Operations and Maintenance"), PageBreak(),
         P("3 Inspection and service intervals", H1),
         table(intervals, [3.1 * inch, 1.3 * inch, 1.4 * inch]),
         P("4 Yaw system", H1),
         P("4.2 Fastener torques", H2),
         table(torque, [2.3 * inch, 0.8 * inch, 1.2 * inch, 1.5 * inch]),
         P("4.3 Brake pads", H2),
         P("Replace the pad set when any pad is below the minimum thickness of 5 mm."),
         P("5 Gearbox", H1),
         P("Use only ISO VG 320 synthetic (PAO) gear oil. The fill capacity is 310 litres."),
         ]
    pdf(OUT / "manuals" / "old" / "T3-maintenance-manual-rev-B.pdf", s,
        "CEDAR RIDGE WIND  |  T3-2.4 Maintenance Manual  |  T3-MM Rev B", "Page {n} of 2")


# --------------------------------------------------------------------------
# Service bulletins: the second replaces the first; both change the manual
# --------------------------------------------------------------------------

def bulletins():
    s = [P("SERVICE BULLETIN", TITLE), Spacer(1, 8),
         P("Bulletin No: SB-2024-07"), P("Effective: 2024-07-15"),
         P("Amends: T3-MM section 4.2"), P("Applies to: all turbines, T01 to T18"), Spacer(1, 10),
         P("Subject: Yaw brake caliper bolt torque increase", H2),
         P("Loose yaw brake caliper bolts were found on T05 and T11 during the spring service. With "
           "immediate effect the tightening torque for the yaw brake caliper bolt (M20) is raised from "
           "420 N·m to 465 N·m. All other values in table 4-1 of the maintenance manual are unchanged."),
         P("Re-torque all caliper bolts at the next scheduled visit and record the work in the turbine log."),
         ]
    pdf(OUT / "bulletins" / "SB-2024-07 yaw brake torque.pdf", s, "CEDAR RIDGE WIND  |  Service Bulletin SB-2024-07")
    s = [P("SERVICE BULLETIN", TITLE), Spacer(1, 8),
         P("Bulletin No: SB-2025-03"), P("Effective: 2025-03-10"),
         P("Supersedes: SB-2024-07"), P("Amends: T3-MM section 4.2"),
         P("Applies to: all turbines, T01 to T18"), Spacer(1, 10),
         P("Subject: Yaw brake caliper bolt torque and washer change", H2),
         P("Thread galling was found on caliper bolts tightened to 465 N·m under bulletin SB-2024-07. "
           "That bulletin is withdrawn. The tightening torque for the yaw brake caliper bolt (M20) is "
           "now 450 N·m, and each bolt must be fitted with a hardened washer, part number YB-2210-W."),
         P("After fitting, carry out a re-torque check after 500 operating hours. Bolts showing galling "
           "must be replaced, not reused."),
         P("Background", H2),
         P("The original manual value of 420 N·m allowed calipers to loosen. The 465 N·m value corrected "
           "that but damaged threads. Testing by the brake supplier showed 450 N·m with a hardened washer "
           "gives the required clamp load without galling."),
         ]
    pdf(OUT / "bulletins" / "SB-2025-03 yaw brake torque rev2.pdf", s, "CEDAR RIDGE WIND  |  Service Bulletin SB-2025-03")


# --------------------------------------------------------------------------
# A scanned inspection report: page 1 has an OCR text layer full of errors,
# page 2 is a picture of handwritten notes with no text at all
# --------------------------------------------------------------------------

def handwriting_page() -> bytes:
    img = Image.new("L", (1275, 1650), 244)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    lines = ["Field notes - T14 - 22 May", "", "ladder section 3: one loose cable clip, refitted",
             "nacelle hatch seal perished - order new", "yaw deck: small oil weep at caliper 6,",
             "   wiped, monitor next visit", "spinner bolts ok"]
    y = 160
    for i, line in enumerate(lines):
        d.text((130 + (i % 3) * 9, y), line, fill=40, font=font)
        y += 92
    for yy in range(0, 1650, 3):                      # scanner banding
        d.line([(0, yy), (1275, yy)], fill=238 + (yy % 7), width=1) if yy % 9 == 0 else None
    buf = io.BytesIO()
    img.rotate(1.4, fillcolor=244).save(buf, "PNG")
    return buf.getvalue()


def scanned_inspection():
    from reportlab.pdfgen import canvas
    path = OUT / "scans" / "inspection T14 2025-05 (scan).pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setTitle("scan0042")
    # What an OCR pass typically produces from a slightly skewed scan.
    ocr = [
        "CEDAR R1DGE WIND          ANNUAL INSPECT1ON REP0RT",
        "",
        "Turbine:  T-14            Date of inspection:  2025-05-22",
        "Inspector:  R. Alvarez    Report No:  IR-T14-2025-05",
        "",
        "1. Gearb0x",
        "Gearb0x oi1 sump temperat ure at rated power:  71 C  (warning limit 80 C)",
        "Oi1 level in sight glass:  norrnal.   No leaks at shaft sea1s.",
        "",
        "2. Yaw systern",
        "Yaw brake pad thickness, thinnest pad:  7 mm   (minirnum 6 mm)",
        "Caliper bolts re-torqued in accordance with current bu11etin.",
        "",
        "3. B1ades",
        "B1ade 2:  leading edge eros1on, category 2, over approx 1.5 m near the tip.",
        "Repair recornmended within 6 months.   B1ades 1 and 3:  no findings.",
        "",
        "4. Tower",
        "Tower bo1t torque check (10 percent sample):  passed.",
        "",
        "Next annua1 inspection due:  2026-05",
        "",
        "Handwritten field notes attached (page 2).",
    ]
    c.setFont("Courier", 10.5)
    y = letter[1] - 1.1 * inch
    for line in ocr:
        c.drawString(1.0 * inch, y, line)
        y -= 17
    c.showPage()
    c.drawImage(ImageReader(io.BytesIO(handwriting_page())), 0, 0, width=letter[0], height=letter[1])
    c.showPage()
    c.save()


# --------------------------------------------------------------------------
# Restricted: a contract summary only management and finance may read
# --------------------------------------------------------------------------

def contract():
    s = [P("Service Agreement Summary", TITLE), Spacer(1, 8),
         P("Document No: CR-SA-SUM"), P("Revision: A"), P("Effective: 2025-01-01"),
         P("Classification: Restricted - management and finance only"), Spacer(1, 10),
         P("Parties and term", H2),
         P("Full-scope service agreement between Cedar Ridge Wind and Norvane Service for turbines T01 "
           "to T18. The term runs to 31 December 2029."),
         P("Commercial terms", H2),
         table([["Item", "Value"],
                ["Annual service fee", "USD 1.84 million, indexed yearly"],
                ["Availability guarantee", "97 percent, measured annually across the fleet"],
                ["Liquidated damages", "USD 21,000 per 0.1 percentage point below guarantee"],
                ["Response time to a stopped turbine", "4 hours on weekdays, 8 hours otherwise"],
                ["Bonus", "USD 9,000 per 0.1 percentage point above 98 percent"]],
               [2.8 * inch, 3.2 * inch]),
         ]
    pdf(OUT / "contracts" / "service-agreement-summary.pdf", s, "CEDAR RIDGE WIND  |  RESTRICTED  |  CR-SA-SUM Rev A")


# --------------------------------------------------------------------------
# Email thread, wiki export, parts list, runbook, shift notes
# --------------------------------------------------------------------------

def email_thread():
    msg = EmailMessage()
    msg["From"] = "Dana Whitfield <dana.whitfield@cedarridgewind.example>"
    msg["To"] = "O&M Technicians <om-techs@cedarridgewind.example>"
    msg["Cc"] = "Priya Nair <priya.nair@norvane.example>"
    msg["Subject"] = "RE: RE: Gearbox oil change interval - T10 to T18"
    msg["Date"] = format_datetime(datetime(2025, 6, 12, 16, 42, tzinfo=timezone(timedelta(hours=-5))))
    msg["Message-ID"] = "<20250612-oil-interval@cedarridgewind.example>"
    msg.set_content("""All,

Decision after this morning's call: from 1 July 2025 the gearbox oil change interval for turbines T10 to T18 is 24 months. T01 to T09 stay on the 36 month interval in the manual. I'll raise a bulletin so it is on record, but treat this email as the instruction until then.

Reason, for anyone who missed the call: the last three samples from T12, T15 and T17 came back at ISO 19/17/14, well above our 16/14/11 target. The second-row machines run hotter and it shows.

We are NOT going to 18 months as Priya suggested below - the sample trend doesn't justify the extra downtime. We will review again after the autumn samples.

Dana

Dana Whitfield | O&M Manager | Cedar Ridge Wind
This email and any attachments are confidential and intended solely for the addressee. If you have received it in error please delete it and notify the sender.

-----Original Message-----
From: Priya Nair <priya.nair@norvane.example>
Sent: Wednesday, June 11, 2025 9:15 AM
To: Dana Whitfield
Subject: RE: Gearbox oil change interval - T10 to T18

> Dana - given the particle counts I'd recommend changing the oil every 18 months on
> T10-T18 and fitting offline filtration. Happy to quote for the filter carts.
>
> Priya
>
> > -----Original Message-----
> > From: Dana Whitfield
> > Sent: Monday, June 9, 2025 2:03 PM
> > Subject: Gearbox oil change interval - T10 to T18
> >
> > Priya, the 36 month interval isn't holding up on the back row. What does Norvane
> > recommend?
""")
    path = OUT / "email" / "2025-06-12 gearbox oil change interval.eml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(msg))


WIKI = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Lockout and tagout (LOTO) - Cedar Ridge Wiki</title>
<meta name="last-modified" content="2025-02-03">
<style>.nav{background:#234} .cookie{position:fixed}</style>
<script>window.analytics=window.analytics||[];analytics.push(['track','pageview']);</script>
</head><body>
<div class="nav"><a href="/">Home</a> | <a href="/hr">HR</a> | <a href="/canteen">Canteen menu</a> |
<a href="/safety">Safety</a> | <a href="/login">Log in</a></div>
<div class="cookie">We use cookies to improve the wiki. <button>Accept all</button> <button>Manage</button></div>
<div id="sidebar"><h3>Popular pages</h3><ul><li>Holiday calendar</li><li>Expense claims</li>
<li>Canteen menu: week 23</li></ul></div>
<div id="content">
<h1>Lockout and tagout (LOTO)</h1>
<p><em>Last updated: 2025-02-03 by Site Safety. Applies to all T3-2.4 turbines.</em></p>
<h2>Before you climb</h2>
<ul>
<li>Minimum two technicians for any climb.</li>
<li>No tower climbing when the 10-minute average wind speed is above 18&nbsp;m/s.</li>
<li>Tell the control room which turbine you are entering and switch it to local (service) mode.</li>
</ul>
<h2>Isolating the turbine</h2>
<ol>
<li>Stop the turbine and wait for the rotor to come to rest.</li>
<li>Apply the rotor lock. Each technician fits a personal red lock and tag to the rotor lock handle.</li>
<li>Isolate and lock the pitch hydraulic supply.</li>
<li>Wait at least 5&nbsp;minutes after applying the rotor lock before entering the hub, so the pitch
accumulators can bleed down.</li>
</ol>
<h2>Hub entry</h2>
<p>Hub entry is not permitted when the 10-minute average wind speed exceeds 12&nbsp;m/s, even though
climbing is allowed up to the higher limit.</p>
<table border="1">
<tr><th>Activity</th><th>Wind limit (10-minute average)</th></tr>
<tr><td>Tower climb</td><td>18 m/s</td></tr>
<tr><td>Hub entry</td><td>12 m/s</td></tr>
<tr><td>Crane lift of major component</td><td>8 m/s</td></tr>
</table>
<h2>Removing locks</h2>
<p>Only the person who fitted a lock may remove it. If that person has left site, the site lead follows
the absent-owner procedure.</p>
</div>
<div id="footer">&copy; Cedar Ridge Wind intranet &middot; <a href="/privacy">Privacy</a> &middot;
<a href="/feedback">Was this page helpful?</a></div>
</body></html>
"""

PARTS = """part_no,description,fits,unit,min_stock,lead_time_weeks,supplier,notes
YB-1040,Yaw brake pad set,T3-2.4,set,4,6,Norvane Braking,"8 pads per set, one set per turbine"
YB-2210-W,"Hardened washer, M20",T3-2.4,each,200,2,Norvane Braking,Required by SB-2025-03
YB-2200,Yaw brake caliper bolt M20x180,T3-2.4,each,96,3,Norvane Braking,
GB-OIL-320,"Gear oil, ISO VG 320 PAO",T3-2.4,208 L drum,6,3,Halden Lubricants,Two drums per oil change
GB-FLT-10,Gearbox inline filter element 10 micron,T3-2.4,each,12,4,Halden Lubricants,

PB-GR-2,"Pitch bearing grease, NLGI 2",T3-2.4,18 kg pail,5,2,Halden Lubricants,
BL-LEP-KIT,Blade leading edge protection kit,T3-2.4,kit,2,10,Skerry Composites,"One kit covers 3 m of leading edge"
GEN-BRG-DE,Generator bearing drive end,T3-2.4,each,1,14,Arlow Bearings,Long lead: keep one on the shelf
GEN-BRG-NDE,Generator bearing non drive end,T3-2.4,each,1,12,Arlow Bearings,
AN-CAL-01,Anemometer (calibrated),all,each,2,5,Windward Instruments,Calibration certificate valid 24 months
HY-ACC-06,Pitch accumulator 6 L,T3-2.4,each,3,8,Brandt Hydraulics,
SR-BRUSH,Slip ring brush set,T3-2.4,set,4,4,Arlow Bearings,
"""

RUNBOOK = """# High wind shutdown and restart

_Runbook OPS-RB-07. Owner: control room. Reviewed 2025-04-18._

## When the turbine stops itself

- The controller stops a turbine automatically when the 10-minute average wind speed reaches **25 m/s** (cut-out).
- A gust of **34 m/s** or more stops it immediately, whatever the average.

## Restart

1. The controller restarts the turbine on its own once the 10-minute average has stayed **below 20 m/s for 10 minutes**.
2. If a turbine has made **3 automatic high-wind stops within 24 hours**, do not let it restart automatically: a manual restart needs the site lead's approval.
3. Log every manual restart in the shift handover notes.

## Who to call

| Situation | Contact |
|---|---|
| Turbine will not restart after wind drops | On-call technician, extension 4410 |
| Several turbines stopped, grid operator asking | Site lead, extension 4401 |
| Structural concern (noise, visible damage) | Stop the turbine and call the site lead |
"""

NOTES = """SHIFT HANDOVER - wk 25 (16-20 Jun 2025)      days -> nights
=====================================================

T07   pitch brgs greased, 0.8kg x3. all ok
T09   yaw caliper bolts re-torqued 450 Nm per SB-2025-03  (NOT 465!! old bulletin is dead)
      new washers fitted all 8 calipers.  re-check due at +500 op hrs
T11   gen DE bearing noisy again. crane booked 14 Aug for swap. spare is on shelf
T14   LE erosion blade 2 - protection kit on order, ETA wk 32
T15   oil sample taken, sent to lab Tues
T03   tripped high wind x2 Weds night, restarted itself both times

misc: torque wrench TW-06 back from cal, cert in office.  332 ft-lb = 450 Nm for the
      guys using the old wrench chart
      forklift battery dead again
"""


def write_text_files():
    (OUT / "wiki").mkdir(parents=True, exist_ok=True)
    (OUT / "wiki" / "lockout-tagout.html").write_text(WIKI, encoding="utf-8")
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    (OUT / "parts" / "parts-list.csv").write_text(PARTS, encoding="utf-8")
    (OUT / "runbooks").mkdir(parents=True, exist_ok=True)
    (OUT / "runbooks" / "high-wind-shutdown.md").write_text(RUNBOOK, encoding="utf-8")
    (OUT / "notes").mkdir(parents=True, exist_ok=True)
    (OUT / "notes" / "shift-handover-2025-wk25.txt").write_text(NOTES, encoding="utf-8")
    # Somebody saved a second copy of the runbook in the wrong folder.
    (OUT / "notes" / "Copy of high-wind-shutdown.md").write_text(RUNBOOK, encoding="utf-8")
    # Who may read what. Anything not matched by a rule is open to everyone.
    (OUT / "access.json").write_text(json.dumps({
        "rules": [{"path": "contracts/*", "groups": ["management", "finance"]}]
    }, indent=2) + "\n", encoding="utf-8")


def main():
    if OUT.exists() and "--keep" not in sys.argv:
        shutil.rmtree(OUT)
    manual_rev_c(); manual_rev_b(); bulletins(); scanned_inspection(); contract()
    email_thread(); write_text_files()
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {len(files)} files to {OUT}")
    for p in files:
        print(f"  {p.relative_to(OUT)}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
