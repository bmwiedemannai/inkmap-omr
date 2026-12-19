#!/usr/bin/env python3
"""Synthetic staff starts for the clef / key reader (18 Dec 2026): LilyPond pages of short systems whose staffs
carry every clef common in choral and orchestral music since 1800, with key signatures from 7 flats to 7 sharps.

Per page: SYS systems (one \\score each, ragged), each of 1-6 staffs (grouped by a bracket, a brace or nothing,
short instrument names or none), every staff its own clef (CLEFS, weighted) and key (-7..7, |k| <= 4 more often);
the time signature on some systems only; 2-8 random notes in the clef's range, some with an accidental right
after the key signature; a staff with "none" prints neither clef nor key (later systems of the 1800 print).
Staff size, line width and the C clef's glyph (LilyPond's "varC" form or the standard one) vary.  Pages are
narrow (the detector reads them fast); damage (blur, 1-bit, thinning / thickening, specks, slight rotation) is
added by --degrade after rendering.
Labels: OUT/labels/<page>.json  [[{clef, sign, line, octave, key, time}, ... per staff top to bottom], ... per system]
Deterministic: seed per page (SEED + page number).
Rounds: CK_SYNTH_V3=1, CK_SYNTH_V4=1, CK_SYNTH_V5=1 (each implies the earlier ones; without them the output of the
earlier rounds is unchanged).
usage: clefkey_synth.py OUT_DIR --pages N [--first K] [--seed S] [--degrade]
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import tempfile

import numpy as np

# LilyPond clef name -> (sign, line, octave change), weight
CLEFS = {
    "treble": ("G", 2, 0, 20), "french": ("G", 1, 0, 1), "treble_8": ("G", 2, -1, 6), "tenorG": ("G", 2, -1, 2),
    "GG": ("G", 2, -1, 1), "treble^8": ("G", 2, 1, 1),
    "soprano": ("C", 1, 0, 6), "mezzosoprano": ("C", 2, 0, 2), "alto": ("C", 3, 0, 9), "tenor": ("C", 4, 0, 8),
    "baritone": ("C", 5, 0, 2), "altovarC": ("C", 3, 0, 2), "tenorvarC": ("C", 4, 0, 2), "baritonevarC": ("C", 5, 0, 1),
    "varbaritone": ("F", 3, 0, 2), "bass": ("F", 4, 0, 15), "subbass": ("F", 5, 0, 1), "bass_8": ("F", 4, -1, 2),
    "percussion": ("perc", 0, 0, 1), "none": ("none", 0, 0, 4),
}
TONIC = {0: "c", 1: "g", 2: "d", 3: "a", 4: "e", 5: "b", 6: "fis", 7: "cis",
         -1: "f", -2: "bes", -3: "es", -4: "as", -5: "des", -6: "ges", -7: "ces"}
# the middle line's pitch per clef (LilyPond absolute notation), for notes in range
MID = {("G", 2): "b'", ("G", 1): "d''", ("C", 1): "g'", ("C", 2): "e'", ("C", 3): "c'", ("C", 4): "a",
       ("C", 5): "f", ("F", 3): "f", ("F", 4): "d", ("F", 5): "b,", ("perc", 0): "b'", ("none", 0): "b'"}
STEPS = "cdefgab"
NAMES = ["Fl.", "Ob.", "Cl.", "Fag.", "Cor.", "Tr.", "Trb.", "Timp.", "Vl. I", "Vl. II", "Va.", "Vc.", "Cb.",
         "S.", "A.", "T.", "B.", "Sopr.", "Alto", "Ten.", "Basso", ""]
# round 4 additions (with round 3's): a key signature with no clef before it (the clef not reprinted or cut off by
# the crop: label "none" with the key), C clefs with no key more often, C / alla breve time more often, and a first
# note with an accidental right after a key-less clef (BGA Nr. 5 tenor: C4 clef, C time, a sharp read as F4)
# round 5 (unseen works: hand copies, old prints, a key signature touching the time signature): other music fonts
# (two handwritten, four engraved; LILYPOND_DATADIR must hold them in fonts/otf), a double line right before the clef
# (hand copies draw one at every staff start), the time signature pushed into the key signature, and a slight
# elastic warp (--degrade) for the look of handwriting
V5 = os.environ.get("CK_SYNTH_V5", "0") == "1"
V4 = V5 or os.environ.get("CK_SYNTH_V4", "0") == "1"
V3 = V4 or os.environ.get("CK_SYNTH_V3", "0") == "1"   # round 3 additions (lyrics, heavy start bars, more C clefs)
V3_WEIGHT = {"soprano": 9, "alto": 11, "tenor": 10}
TIMES = ["4/4", "3/4", "2/4", "6/8", "3/8", "2/2", "C", "12/8", "9/8"]
TIMES_W4 = [2, 1, 1, 1, 1, 3, 4, 1, 1]
FONTS = ["haydn", "beethoven", "sebastiano", "gutenberg1939", "lilyjazz", "improviso"]  # none has the varC glyph
START_BARS = [".|", "||", "|", ".|."]


def shift(pitch, steps):
    """LilyPond absolute pitch ("b'", "d", "b,") moved by diatonic steps"""
    name = pitch.rstrip("',")
    octv = pitch.count("'") - pitch.count(",")
    i = STEPS.index(name[0]) + steps
    octv += i // 7
    n = STEPS[i % 7]
    return n + ("'" * octv if octv > 0 else "," * (-octv))


def staff_music(rng, lab):
    mid = MID[(lab["sign"], lab["line"])]
    notes = []
    first = 0.6 if V4 and lab["key"] == 0 else 0.35
    for i in range(rng.randint(2, 8)):
        p = shift(mid, rng.randint(-6, 6))
        if rng.random() < (first if i == 0 else 0.1):
            p = p[0] + rng.choice(["is", "es", "isis" if rng.random() < 0.1 else "is"]) + p[1:]
        notes.append(p + rng.choice(["4", "8", "2", "16", "4."]))
    return " ".join(notes)


def page_ly(rng, page):
    size = rng.choice([13, 14, 15, 16, 17, 18, 20, 22])
    width = rng.uniform(60, 95)
    out = ['\\version "2.24.0"', f"#(set-global-staff-size {size})",
           "\\paper { paper-width = %.1f\\mm paper-height = 520\\mm page-count = 1 indent = 0 left-margin = 6\\mm "
           "right-margin = 4\\mm top-margin = 6\\mm bottom-margin = 6\\mm ragged-right = ##t "
           "system-system-spacing.basic-distance = #%d print-page-number = ##f tagline = ##f }"
           % (width + 14, rng.randint(9, 16))]
    font = rng.choice(FONTS) if V5 and rng.random() < 0.5 else None
    if font:
        out.append('\\paper { #(define fonts (set-global-fonts #:music "%s" #:brace "%s")) }' % (font, font))
    labels = []
    used = 0
    budget = rng.randint(10, 16)          # staffs per page
    while used < budget:
        n = rng.choice([1, 1, 2, 2, 3, 3, 4, 4, 5, 6])
        n = min(n, budget - used)
        used += n
        group = rng.choice(["StaffGroup", "ChoirStaff", "GrandStaff", None])
        if V4:
            time_ = rng.choices(TIMES, TIMES_W4)[0] if rng.random() < 0.5 else None
        else:
            time_ = rng.choice(TIMES) if rng.random() < 0.3 else None
        varc = rng.random() < 0.4 and font is None
        start_bar = rng.choice(START_BARS) if V5 and rng.random() < 0.15 else None
        sys_lab, staffs = [], []
        keys_common = rng.choice(list(TONIC))
        for _s in range(n):
            names = list(CLEFS)
            clef = rng.choices(names, [(7 if V4 and c == "none" else V3_WEIGHT.get(c, CLEFS[c][3])) if V3
                                       else CLEFS[c][3] for c in names])[0]
            if clef in ("alto", "tenor", "baritone") and varc:
                clef = {"alto": "altovarC", "tenor": "tenorvarC", "baritone": "baritonevarC"}[clef]
            sign, line, octv, _w = CLEFS[clef]
            key = keys_common if rng.random() < 0.7 else rng.choices(list(TONIC), [3 if abs(k) <= 4 else 1
                                                                                  for k in TONIC])[0]
            if V4 and sign == "C" and rng.random() < 0.3:
                key = 0
            key_only = V4 and clef == "none" and rng.random() < 0.6
            lab = {"clef": clef, "sign": sign, "line": line, "octave": octv,
                   "key": key if clef != "none" or key_only else 0, "time": time_}
            if V5:
                lab.update(font=font or "emmentaler", start_bar=start_bar)
            sys_lab.append(lab)
            mods = []
            if clef == "none":
                mods += ["\\omit Staff.Clef"] + ([] if key_only else ["\\omit Staff.KeySignature"])
                cl = "\\clef treble"
            else:
                cl = f'\\clef "{clef}"'
            if time_ is None:
                mods.append("\\omit Staff.TimeSignature")
            elif V5 and lab["key"] != 0 and rng.random() < 0.15:
                # crowded engraving: the time signature touches or overlaps the last accidental of the key
                mods.append(f"\\override Staff.TimeSignature.extra-offset = #'({-rng.uniform(0.5, 1.2):.2f} . 0)")
            tm = f"\\time {time_}" if time_ and time_ != "C" else ("\\defaultTimeSignature \\time 4/4"
                                                                    if time_ == "C" else "\\time 4/4")
            if start_bar and not staffs:
                tm += f' \\bar "{start_bar}"'
            name = rng.choice(NAMES) if rng.random() < 0.5 else ""
            iname = f'\\with {{ instrumentName = "{name}" shortInstrumentName = "{name}" }}' if name else ""
            music = staff_music(rng, lab)
            body_staff = (f"\\new Staff {iname} {{ {' '.join(mods)} {cl} \\key {TONIC[lab['key']]} \\major {tm} "
                          f"\\cadenzaOn {music} \\cadenzaOff \\bar \"|\" }}")
            if V3 and rng.random() < 0.35:
                # lyrics under or over the staff, as in vocal parts (BGA voice strips carry both)
                words = " ".join(rng.choice(["Eh", "re", "sei", "dir", "Gott", "Lob", "und", "Dank", "Herr", "Ho",
                                             "san", "na", "Ky", "ri", "e", "Glo", "ri", "a"])
                                 for _ in range(music.count(" ") + 1))
                sid = f"s{len(staffs)}"
                where = f'\\with {{ alignAboveContext = "{sid}" }}' if rng.random() < 0.4 else \
                    f'\\with {{ alignBelowContext = "{sid}" }}'
                body_staff = (f'\\new Staff = "{sid}" {iname} {{ \\new Voice = "v{sid}" {{ {" ".join(mods)} {cl} '
                              f'\\key {TONIC[lab["key"]]} \\major {tm} \\cadenzaOn {music} \\cadenzaOff \\bar "|" }} }} '
                              f'\\new Lyrics {where} \\lyricsto "v{sid}" {{ {words} }}')
            staffs.append(body_staff)
        body = "\n".join(staffs)
        if group and n > 1:
            body = f"\\new {group} << {body} >>"
        else:
            body = f"<< {body} >>"
        lw = rng.uniform(0.55, 1.0) * width
        start = ""
        if V3 and rng.random() < 0.5:
            # a heavy start bar (old prints: a thick line, often with a thin one, right before the clef), also on
            # single staffs, and brackets of other weights
            start = (f"\\override SystemStartBar.collapse-height = #1 "
                     f"\\override SystemStartBar.thickness = #{rng.uniform(1.5, 9):.1f} }} "
                     f"\\context {{ \\StaffGroup \\override SystemStartBracket.thickness = #{rng.uniform(0.2, 0.8):.2f} }} "
                     f"\\context {{ \\ChoirStaff \\override SystemStartBracket.thickness = #{rng.uniform(0.2, 0.8):.2f} ")
        # no line breaks: a staff whose music ends early leaves a broken system's later lines, and the page
        # would show more staffs than are labelled (a long system runs past the margin instead)
        if start_bar:
            # the bar line goes before the clef, as drawn in hand copies
            start += ("\\override BreakAlignment.break-align-orders = #(make-vector 3 '(left-edge staff-bar clef "
                      "key-cancellation key-signature time-signature)) ")
        out.append(f"\\score {{ {body} \\layout {{ line-width = {lw:.1f}\\mm "
                   f"\\context {{ \\Score \\omit BarNumber "
                   f"\\override NonMusicalPaperColumn.line-break-permission = ##f {start}}} }} }}")
        labels.append(sys_lab)
    return "\n".join(out), labels


def degrade(path, rng):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if rng.random() < 0.5:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.4:
        k = np.ones((2, 2), np.uint8)
        im = cv2.erode(im, k) if rng.random() < 0.5 else cv2.dilate(im, k)
    if rng.random() < 0.5:
        noise = np.random.default_rng(rng.randint(0, 1 << 30)).random(im.shape) < rng.uniform(0.0005, 0.004)
        im[noise] = 0
    if rng.random() < 0.4:
        im = np.where(im < rng.randint(110, 190), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        h, w = im.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-0.6, 0.6), 1.0)
        im = cv2.warpAffine(im, m, (w, h), borderValue=255)
    if V5 and rng.random() < 0.3:
        # slight elastic warp: smooth random displacements of about a pixel (the unsteady line of a pen)
        h, w = im.shape
        g = np.random.default_rng(rng.randint(0, 1 << 30))
        amp, sigma = rng.uniform(0.6, 1.6), rng.uniform(6, 14)
        dx = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        dy = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        dx *= amp / max(float(np.abs(dx).max()), 1e-6)
        dy *= amp / max(float(np.abs(dy).max()), 1e-6)
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        im = cv2.remap(im, xs + dx, ys + dy, cv2.INTER_LINEAR, borderValue=255)
    if rng.random() < 0.4:
        im = np.clip(im.astype(np.int16) - rng.randint(0, 40) + np.random.default_rng(
            rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 12), im.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(path, im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pages", type=int, required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--degrade", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    if V5 and not os.path.exists(os.path.join(os.environ.get("LILYPOND_DATADIR", "/nonexistent"), "fonts", "otf",
                                              "lilyjazz-20.otf")):
        raise SystemExit("CK_SYNTH_V5 needs LILYPOND_DATADIR: a copy of LilyPond's data dir with the fonts in fonts/otf")
    os.makedirs(f"{a.out}/pages", exist_ok=True)
    os.makedirs(f"{a.out}/labels", exist_ok=True)
    for p in range(a.first, a.first + a.pages):
        pid = f"s{p:05d}"
        if os.path.exists(f"{a.out}/pages/{pid}.png"):
            continue
        rng = random.Random(a.seed + p)
        ly, labels = page_ly(rng, p)
        with tempfile.TemporaryDirectory() as td:
            open(f"{td}/{pid}.ly", "w").write(ly)
            r = subprocess.run(["lilypond", "-s", "--png", f"-dresolution={a.dpi}", "-o", f"{td}/{pid}",
                                f"{td}/{pid}.ly"], capture_output=True, text=True)
            pngs = sorted(f for f in os.listdir(td) if f.endswith(".png"))
            if r.returncode != 0 or len(pngs) != 1:
                print(pid, "FAIL", r.returncode, len(pngs), r.stderr[-300:], flush=True)
                continue
            shutil.move(f"{td}/{pngs[0]}", f"{a.out}/pages/{pid}.png")
        if a.degrade:
            degrade(f"{a.out}/pages/{pid}.png", rng)
        json.dump(labels, open(f"{a.out}/labels/{pid}.json", "w"))
        print(pid, sum(len(s) for s in labels), flush=True)


if __name__ == "__main__":
    main()
