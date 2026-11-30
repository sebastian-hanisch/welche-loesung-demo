"""PDF-Bericht zum Hauptbild (fpdf2, Kernschrift Helvetica; nur Zeichen aus Latin-1)."""

from fpdf import FPDF

import wlo_constants as C
import wlo_evaluation as ev

_REPLACEMENTS = {"„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'", "–": "-", "—": "-",
                 "→": "->", "≤": "<=", "≥": ">=", "−": "-", "•": "-", "…": "...", "€": "EUR"}


def latin1(text: str) -> str:
    """Markdown-Fettdruck entfernen und Zeichen ersetzen, die die Kernschrift nicht kennt."""
    text = text.replace("**", "")
    for old, new in _REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def report_lines(a: ev.Analysis) -> list[str]:
    s = a.settings
    lines = [
        f"Bedingung: {C.CONDITIONS[s.bed]}; Verfahren: {ev.rule_label(s.spec)}",
        f"Ziehungen: {ev.thousands(s.n)}; Zufalls-Seed: {s.seed}",
        "",
        f"Lösungen: {a.z}",
        f"Berechneter Abstand zur Gleichverteilung: {ev.de(a.tv, 4)}",
        f"Häufigste / seltenste Lösung (Vielfaches von 1/Z): {ev.de(a.max_ratio)} / {ev.de(a.min_ratio)}",
        f"Gezogene Richtungen je Lösung: {ev.de(a.bits, 1)} (alles neu würfeln: {ev.de(ev.rejection_bits(s.bed), 1)})",
        f"Chi-Quadrat-Test (Schwelle 0,01): p-Wert {ev.p_text(a.p_value)}",
        f"Abstand in der Stichprobe: {ev.de(a.sample_tv)} (faire Ziehung im Mittel {ev.de(a.fair_sample_tv)})",
        "",
        ev.verdict_experiment1(a)[1],
        "",
        ev.verdict_trap(a)[1],
    ]
    return lines


def build_pdf(a: ev.Analysis) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin1("Welche Lösung bekommt man?"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, latin1("Straßennetz mit 3 x 3 Kreuzungen und 12 Straßen: ein ausgedachtes Bild, keine Verkehrsplanung."),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    for line in report_lines(a):
        if line:
            pdf.multi_cell(0, 5.5, latin1(line), new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(2.5)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Vergleich", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for row in ev.comparison_rows(a.settings):
        pdf.multi_cell(0, 5, latin1(f"{row['verfahren']}: Abstand {ev.de(row['tv'])}, gezogene Richtungen je Lösung {row['aufwand']}"),
                       new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
