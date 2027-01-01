# inkmap-omr

Tools for optical music recognition of printed scores, built around one idea: label
**every ink pixel of a page with the symbol it belongs to**, and work from that map.

- **Detector.** A small U-Net (1.2 M parameters, CPU) that turns a page image into a
  class map: staff and ledger lines, filled and hollow noteheads, stems, beams, flags,
  rests, dots, clefs by kind, key and bar accidentals by kind, time signatures, bar
  lines by kind, slurs, ties, dynamics, text (32 classes), with a confidence per pixel.
  It is trained on LilyPond renders only, whose pixel labels are exact.
- **Checker.** Takes the reading of any OMR engine (notes with their positions on the
  page) and flags the bars where the reading disagrees with the ink: a notehead nobody
  read, a note without a head, a missing or unread accidental, a pitch off the staff
  position, a rhythm the stems and beams do not show. Each bar gets a risk and the
  reasons; the ink ledger adds what ink in a bar no note of the reading explains.
- **Map reader.** A transformer that reads one staff from the detector's maps
  (not from the image) into notes: a second, independent opinion on every bar, and a
  page survey (systems, staffs, clefs, keys, bar counts) that needs no other engine.
- **Synthetic pages.** Random music rendered with LilyPond in many engraving styles,
  re-rendered in colours for exact pixel labels, and degraded like scans and photos.

The aim is not one more engine that is right 95 % of the time, but to know **which
bars to look at**: every decision here carries a confidence or a reason.

## Quick start

Needs Python ≥ 3.11 with `numpy`, `opencv-python-headless` and `torch` (CPU is
enough); `onnxruntime` makes the detector about a third faster. Nothing has to be
installed: `bin/inkmap` runs from a checkout (`pip install -e .` gives an `inkmap`
command as well).

```sh
bin/inkmap detect --overlay --out out page.png   # out/page.cls.png, .conf.png, .overlay.jpg
bin/inkmap staves --fine --model unet_det_N_v9gen2.pt --out out page.png
                                                  # staves and systems, with confidence
bin/inkmap survey --out survey.json page1.png page2.png
                                                  # per staff: clef, key, time, bars, notes
bin/inkmap --help                                 # all commands
```

`survey` and `read` need the reader weights, which are too large for git: see
[Models](#models).

Page images work best at 200–400 dpi; every command first measures the staff space
and rescales the page to the detector's training scale.

## Checking a reading

`inkmap check --manifest FILE --out check.json` takes a manifest that lists, per page
image, the bars of the reading with their notes and note positions:

```json
{"version": 1, "pages": [{"image": "page/p001.png", "bars": [
  {"id": "P1/s1/b1", "clef": "F4", "key": -2, "notes": [
    {"x": 2161, "y": 1200, "step": "F", "alter": 0, "octave": 3, "dur": "1",
     "voice": "1", "chord": false, "rest": false, "tie": false}]}]}]}
```

and writes per bar `{"checked", "flags", "flag_pos", "risk", "review", "not_checked"}`.
`checked: false` means nothing could be verified in that bar; `not_checked` lists the
checks that were not possible. `--photo` is for phone photos.

The same manifest feeds

- `inkmap read --manifest FILE --out reader.json`: the map reader's word on every bar
  (`agrees`, its own reading, whether the bar fills the metre, a confidence), and the
  staffs the engine did not read at all;
- `inkmap ledger --manifest FILE --out ink.json`: unexplained ink per bar (an
  unclaimed head, dot or rest, a hollow head read filled, a breve read shorter, …).

The manifests these tools were run on are written from homr's readings (homr's
`imgpos` gives the note positions); any engine that reports where its notes are can be
checked the same way. The full format and the meaning of every flag
are in the docstrings of `src/inkmap_omr/check.py`, `reader_job.py` and
`ink_ledger.py`.

## Commands

| command | module | what |
|---|---|---|
| `detect` | `detect` | class map, confidence map and overlay of page images |
| `staves` | `staves_map` | staves and systems from the class map, with confidence and reasons |
| `survey` | `survey` | what is on each page, without another engine |
| `check` | `check` | flag bars where a reading disagrees with the ink |
| `ledger` | `ink_ledger` | ink in a bar that the reading does not explain |
| `read` | `reader_job` | the map reader's opinion on every bar of a reading |
| `adapt`, `adapt-style` | `reader_adapt`, `reader_adapt_style` | adapt the reader to one document without a truth (opt-in) |
| `synth`, `synth-style`, `synth-color`, `synth-noise` | `synth_*` | synthetic pages and their pixel labels |
| `detector-train`, `detector-eval`, `detector-onnx` | `detector_train`, `detector`, `detector_onnx` | train, score and export the detector |
| `reader-data`, `reader-train`, `reader-finetune`, `reader-eval` | `reader_*` | data, training and scoring of the reader |
| `reader-jobreal`, `reader-real`, `check-real`, `reader-real-report` | | labels and scores from real scans |
| `reader-n9`, `reader-orchlabels`, `reader-lymarks`, `reader-petersmarks`, `reader-barlen` | `reader_*` | real-scan labels from a print registration or a full score, their marks, a bar-length check |
| `reader-relabel` | `label_rules` | print-aware rules on real-scan labels (text ties, tie-carried and courtesy signs, rests, fermatas, printed heads; all off unless asked for); `--checked-wins`, `--screen` (r6) |
| `reader-cv` | `reader_cv` | real label rows with chords or two voices, written from a trusted text and checked against the detector's heads; partial labels for the head and graph builders only |
| `reader-markeval`, `reader-unexplained`, `reader-confirm` | `reader_*` | notes and marks scored on labelled real staves; ink a reading does not explain; one reader confirmed by another |
| `staves-classic`, `staffspace` | | staves by run lengths; staff space of an image |
| `tag`, `reader-tag` | `page_tag`, `reader_tag` | image-type tag (experiment, off by default) |

Each module's docstring describes its method, its output format and the measurements
behind its constants.

## Models

`models/MODELS.json` lists every model with its size, sha256 and what it was trained
on.

| file (under `models/`) | what | training data |
|---|---|---|
| `synth/model/unet_det_N_v9gen2.{pt,onnx}` | general detector, 32 classes | LilyPond renders only |
| `synth/model/unet_det_{L,M}.{pt,onnx}` | 17-class detectors; the L+M ensemble is the checker's default on scans | LilyPond renders only |
| `synth/e11c/model_m9/reader.pt` | map reader M9 (15.7 M parameters; notes, marks, dynamics, flags), the default of `read` | reader v4 fine-tuned further on real and synthetic staves, see below |
| `synth/e11c/model_m7/reader.pt` | map reader M7, the default of `read` until 17 Dec 2026 | as M9, two rounds fewer |
| `synth/e11c/model_v4/reader.pt` | map reader v4 (15.7 M parameters); confirms M9 in `read`, default of `survey` and `adapt` | renders, then fine-tuned on real staves, see below |
| `synth/e11c/model_head_t2f0s0/model.pt` | head reader t2f0s0 (one answer per detected note head; `read --vote --vote-head`) | detector maps of real and synthetic staves, ties from the checked BWV 248 text |
| `synth/e11c/model_graph_r3c0/graph.pt` | notation-graph reader r3c0 (0.6 M parameters; `read --vote --vote-graph`) | as the head reader |
| `synth/e11c/model_m13/reader.pt` | map reader M13, the M reader of the vote from round 3 (`read --vote --model`) | M9's recipe on the relabelled real staves (ties as printed) |
| `synth/e11c/model_m20/reader.pt` | map reader M20, the M reader of the production vote since 29 Dec 2026 (before it M16, `model_m16`; `read --vote --model`) | M13's recipe with checked bars of 14 public-domain prints, two-voice bars included |
| `synth/e11c/model_head_r3s1/model.pt` | head reader r3s1 (round 3; `read --vote --vote-head`) | as t2f0s0, relabelled staves |
| `synth/e11c/model_graph_r4c0/graph.pt` | notation-graph reader r4c0 (round 3; `read --vote --vote-graph`) | as r3c0, relabelled staves |

The reader weights (62.8 MB each) are not in git; download them (`read` needs both):

```sh
mkdir -p models/synth/e11c/model_v4 models/synth/e11c/model_m9
curl -L -o models/synth/e11c/model_v4/reader.pt \
    https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/reader.pt
curl -L -o models/synth/e11c/model_m9/reader.pt \
    https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/model_m9/reader.pt
sha256sum models/synth/e11c/model_*/reader.pt     # compare with models/MODELS.json
```

The vote (`read --vote RULE`, 21 Dec 2026: homr, M9, v4 and two more readers per bar; the
production rule is passed by partitur's `e11c_jobread`: `r6c+tie`, since 26 Dec 2026
`r6c+tie+fill`, then `r6c+tie+fill+hrange+lfit+tieg`, since 27 Dec `...+dots2`, since
28 Dec `...+dots2+sysfill+ctie+gconf+clefw+breve+breve2+mpick`, since 29 Dec
`...+mpick+clefin` with reader M20, then `...+clefin+hstem+tupl`, since 30 Dec also with
`--long-lines squeeze --staff-sizes two`, since 31 Dec `...+hstem+tupl+ddot`,
since 1 Jan 2027 `...+ddot+keyin`) also needs the head and
graph readers; `read --vote` checks the head and graph readers against their sha256 here:

```sh
mkdir -p models/synth/e11c/model_head_t2f0s0 models/synth/e11c/model_graph_r3c0
curl -L -o models/synth/e11c/model_head_t2f0s0/model.pt \
    https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/model_head_t2f0s0/model.pt
curl -L -o models/synth/e11c/model_graph_r3c0/graph.pt \
    https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/model_graph_r3c0/graph.pt
```

The round-3 models (M13, head reader r3s1, graph reader r4c0; partitur's `e11c_jobread`
`--vote-models r3`):

```sh
for f in model_m13/reader.pt model_head_r3s1/model.pt model_graph_r4c0/graph.pt; do
    mkdir -p models/synth/e11c/$(dirname $f)
    curl -L -o models/synth/e11c/$f https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/$f
done
```

Reader v4 was fine-tuned on staves cut from real page images: 18,607 bars of Bach's
Weihnachtsoratorium BWV 248 (scans of the Neue Bach-Ausgabe and the Bach-Gesellschaft
edition, labels from a hand-checked text), 695 bars of Vivaldi's Gloria RV 589 (renders
of two typeset full scores, labels from a hand-checked text) and 260 bars of Mozart's
Requiem (scan of the old Breitkopf & Härtel score, labels from bars two readers agreed
on). The detectors have seen no scan at all.

Credit: one of the two Gloria scores (IMSLP 12032) is by the Kreuznacher Diakonie Kantorei,
Bad Kreuznach (http://www.kantoreiarchiv.de), licensed CC BY 3.0
(https://creativecommons.org/licenses/by/3.0/). The M readers fine-tuned from v4 (M7 to M20)
use the same Gloria staves.

Reader M7 (16 Dec 2026) is reader v4 fine-tuned in eight more rounds on staves of
several printed editions of BWV 248, of the Peters and Breitkopf scores of Haydn's
Schöpfung and on LilyPond renders with marks, dynamics and flags; it reads more bars
right than v4 but agrees with homr on more of homr's errors, so `read` accepts a bar
only when v4 agrees too (`--confirm`, default v4; `--confirm none` for M7 alone).
Wrong among agreed bars on held-out BWV 248 and Vivaldi Gloria pages: M7 alone
0.82 %, v4 alone 0.48 %, M7 confirmed by v4 0.31 %.

Reader M9 (17 Dec 2026) is M7 fine-tuned two more rounds (repeated-note runs and 32nd
figures, notes on ledger lines, rebuilt labels; LilyPond clones of 16 public-domain
pages checked by a reader and two judges, 13 of them also as real staves). On held-out
NBA orchestra staves, read as `read` reads them (the reader is not told the metre: ctx:?),
it gets 96.2 % of the bars fully right, 97.4 % with the decode-time repairs of `read`
(`--run-repair`: a run one note short, 32nds read as 16ths, each bar measured by the
part's usual bar length where no time signature is read; 59 bars wrong -> right, none
right -> wrong). Told the movement's metre (`reader_markeval`, which also runs the
fermata arc check of `ink_fermata`; `read` does not) the same staves give 96.3 % and
98.0 % (M7 96.6 %). On held-out BWV 248 pages and the Ricordi Gloria, confirmed by v4,
wrong among agreed bars stay at 1 of 1,022 and 0 of 549.

Checkpoints (`.pt`) are Python pickles: load only files you trust. The ONNX exports
give the same class maps bit for bit.

## Where files are looked for

| variable | meaning |
|---|---|
| `INKMAP_WORK` | work directory for training data, caches and your own models (default `./work`) |
| `INKMAP_MODELS` | shipped models (default `models/` of the checkout); same layout as the work directory, which is searched first |
| `INKMAP_PROJECT` | a score project, for the few modes that compare with a hand-checked text (below) |
| `INKMAP_DEGRADE` | directory of another `degrade.py` (photo/scan simulation) |
| `INKMAP_FONTCONFIG` | fontconfig file that pins LilyPond's text fonts, so renders are the same on every host |

A model given as a bare file name or as `synth/model/NAME` is looked up in both model
directories. The older names `E11C_WORK`, `E11C_OUT`, … are still read.

## Training

Detector, on synthetic pages (needs LilyPond 2.24 and `pdftoppm`):

```sh
bin/inkmap synth --pages 1200 --out work/synth          # random music, clean/scan/photo
bin/inkmap synth-color --synth work/synth --cls5        # exact 32-class pixel labels
bin/inkmap detector-train train --synth work/synth --labels v5 --out work/synth/model
bin/inkmap detector-onnx export work/synth/model/unet_det.pt
```

Reader, on the detector's maps of degraded synthetic pages, then on real staves:

```sh
bin/inkmap reader-data gen --pages 2500
bin/inkmap reader-data maps --det v5
bin/inkmap reader-train --out work/synth/e11c/my_reader
bin/inkmap reader-jobreal ...        # real staves labelled by a job's agreeing readings
bin/inkmap reader-finetune --init reader.pt --real DIR --synth DIR --out DIR
```

The module docstrings give the exact recipes of the shipped models. Everything is
seeded per page: a rerun gives the same pages and labels.

## Measured

Numbers from the project these tools grew in (one source at a time, an engine's
reading checked by the checker, the reader and a risk model on top):

| source | wrong bars marked | right bars marked |
|---|---|---|
| Vivaldi Gloria, engraved vocal score, 7 movements | 74 of 80 | 50 of 1,008 |
| BWV 248, held-out movements, two 19th/20th-century prints | 114 of 116 | 57 of 1,145 |
| 26 small test cases (synthetic, scans, one phone photo) | 56 of 58 | 40 of 368 |

Detector on real scans (held-out BWV 248 movements, five prints; measured with the
first 32-class model): noteheads found 0.994 at precision 0.995, required accidentals
0.987, note values 0.990. Symbols: fermatas complete, slurs ≥ 98 % found, ties 92 %,
trills 83 %.

Limits that were measured, not assumed: old, worn prints stay hard (on one, two thirds
of the bars are marked); C clefs are read worse than G and F clefs; about half of the
wrong bars that stay unmarked carry no sign at all. Lyrics are not read.

## Determinism

The same input gives the same bytes on one CPU family (Zen 2 and Zen 4/5 differ in
single pixels). No random ids, no wall-clock times and no absolute paths go into
results; models are recorded by file name and sha256.

## Score-project modes

A few modes compare with the hand-checked text of a score project: `check --mdir`,
`check` without `--manifest`, `check-real`, `reader-eval real`, `reader-real` and
`staves --sig-eval`. They read the project's files through `INKMAP_PROJECT` (a
directory with `movements.json`, `orchestra.json` and `scripts/`) and its readings in
the work directory, and stop with a message without them. `reader-data gen` mixes a project's text into its random music
when one is set.

## Origin and names

The modules were written for a new edition of Bach's Weihnachtsoratorium and for
reading old public-domain prints at scale, and were moved here unchanged in what they
compute (`ORIGIN`, `tools/from_partitur.py`). Comments and docstrings still use that
project's experiment numbers: **E11** or E11a/b is the detector and checker, **E11c**
the map reader, **E11d** the ink ledger; dated notes ("30 Nov 2026") and "log" refer
to its measurement log. Result fields and file names (`e11.*` marks,
`.e11staves.json`, `synth/e11c/`) keep their names so that existing results stay
comparable.

## Tests

```sh
for t in tests/test_*.py; do python -I "$t" || break; done
```

Plain asserts, no test framework and no network; the detector is replaced by maps
drawn by hand, except in `test_smoke.py`, which runs the shipped detector on a drawn
staff.

## Licence

GNU Affero General Public License, version 3 or later (`LICENSE`).
`third_party/sheetscan/degrade.py` is from sheetscan (AGPL-3.0).

The reader weights to download (see "Models"; not the detectors in git) are under CC0 1.0
(https://creativecommons.org/publicdomain/zero/1.0/); a `.license` file lies next to each.
Reader v4 and the M readers keep the credit for IMSLP 12032 (CC BY 3.0) given above.
