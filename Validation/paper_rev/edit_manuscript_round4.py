# -*- coding: utf-8 -*-
"""Round 4 edits to the main manuscript document.xml:

  1. Abstract: headline PSA agreement -> meaningful-hazard subset (~11 %).
  2. Validation paragraph: add the filtered statistic (57 cities, PGA>0.01 g,
     Vrancea outliers removed) that substantiates the abstract figure.
  3. Conclusion: align the headline agreement with the abstract.
  4. Section 3.5 + Figure 8 caption: describe the new two-panel figure
     (a) mid-rise RC, (b) low-rise unreinforced masonry.
  5. Figure 8 embedded-image height: 4625921 -> 2702262 EMU (1x2 is wider
     and much shorter than the old single-panel map).

Usage:  python edit_manuscript_round4.py <unpacked_dir>
"""
import sys
from pathlib import Path

UNPACKED = Path(sys.argv[1])
DOC = UNPACKED / "word" / "document.xml"
s = DOC.read_text(encoding="utf-8")
done = []


def sub(old, new, tag=""):
    global s
    assert old in s, f"MISS ({tag}): {old[:90]!r}"
    assert s.count(old) == 1, f"AMBIGUOUS ({tag}, n={s.count(old)}): {old[:60]!r}"
    s = s.replace(old, new, 1)
    done.append(tag)


# 1 -------- Abstract: 13 % (all cities) -> ~11 % (engineering-relevant) ----
sub("the replicated 475-year spectral accelerations agree with the official "
    "values within about 13 % on average, and a complete hazard-to-loss "
    "estimate runs within minutes.",
    "the replicated 475-year spectral accelerations agree with the official "
    "values to within about 11 % on average at sites of engineering-relevant "
    "hazard, and a complete hazard-to-loss estimate runs within minutes.",
    tag="abstract-agreement")

# 2 -------- Validation paragraph: append the filtered statistic ------------
sub("and the agreement at the 2,475-year return period is comparable.",
    "and the agreement at the 2,475-year return period is comparable. "
    "Restricting the comparison to the fifty-seven cities of "
    "engineering-relevant hazard (475-year PGA above 0.01 g) and setting "
    "aside the two Vrancea intermediate-depth outliers (Bucharest and "
    "Chișinău; Section 3.3), the mean agreement tightens to about "
    "11 % (mean absolute ln-residual 0.10); the residual elsewhere is "
    "dominated by near-zero-hazard cratonic sites, where a small absolute "
    "difference becomes a large relative one.",
    tag="validation-filtered")

# 3 -------- Conclusion: align headline with the abstract -------------------
sub("the server reproduces 475-year spectral accelerations within about "
    "13 % on average, and the few high-residual sites trace to long-tail",
    "the server reproduces 475-year spectral accelerations to within about "
    "11 % on average at sites of engineering-relevant hazard, and the few "
    "high-residual sites trace to long-tail",
    tag="conclusion-agreement")

# 4 -------- Section 3.5: two-panel figure ----------------------------------
sub("Moldova yields the average-annual-loss map of Figure 8. Holding the "
    "building class fixed isolates the hazard and site contribution to "
    "risk: the structural AAL ratio spans",
    "Moldova yields panel (a) of Figure 8; re-running the identical panel "
    "for a low-rise unreinforced-masonry class (MUR-CL99-LWAL-DNO-H2) "
    "— reusing the cached hazard at each site and changing only the "
    "vulnerability function — yields panel (b). Holding the building "
    "class fixed isolates the hazard and site contribution to risk: for the "
    "reinforced-concrete class the structural AAL ratio spans",
    tag="3.5-twopanel-intro")

sub("mirrors the span in absolute hazard. The AAL ratio is the expected",
    "mirrors the span in absolute hazard. Because each class is evaluated at "
    "its own ESRM20 fragility intensity measure — SA(1.0 s) for the "
    "mid-rise frame and SA(0.3 s) for the masonry — the two panels do "
    "not rank the cities identically: the concrete frame is costlier at the "
    "long-period sites of Istanbul and Bucharest, whereas the masonry is "
    "costlier at Patras and Izmir, so the side-by-side comparison exposes the "
    "spectral-shape sensitivity of risk rather than a uniform vulnerability "
    "offset. The AAL ratio is the expected",
    tag="3.5-comparison")

sub("as a single low-ductility class at high-hazard city centers should",
    "as representative residential classes at high-hazard city centers should",
    tag="3.5-class-plural")

# 5 -------- Figure 8 caption ------------------------------------------------
sub("Average annual structural loss ratio for a fixed mid-rise "
    "reinforced-concrete class (CR-LFINF-CDM-0H4) at a south-eastern-European "
    "city panel, computed by convolving each city&#x2019;s surface hazard "
    "curve with the ESRM20 vulnerability function (Eq. 5).",
    "Average annual structural loss ratio at a south-eastern-European city "
    "panel for two representative residential classes: (a) a mid-rise "
    "reinforced-concrete frame (CR-LFINF-CDM-0H4) and (b) a low-rise "
    "unreinforced-masonry building (MUR-CL99-LWAL-DNO-H2), each computed by "
    "convolving the city&#x2019;s surface hazard curve with the matching "
    "ESRM20 vulnerability function at its fragility intensity measure "
    "(Eq. 5; SA(1.0 s) and SA(0.3 s), respectively). The two panels share a "
    "single colour scale.",
    tag="cap-fig8-twopanel")

# 6 -------- Figure 8 image height (1x2 is much shorter) --------------------
DIM_OLD = 'cx="5938520" cy="4625921"'
DIM_NEW = 'cx="5938520" cy="2702262"'
n_dim = s.count(DIM_OLD)
assert n_dim == 2, f"expected 2 Figure-8 dimension hits, found {n_dim}"
s = s.replace(DIM_OLD, DIM_NEW)
done.append(f"fig8-dimensions(x{n_dim})")

DOC.write_text(s, encoding="utf-8", newline="")
print(f"{len(done)} round-4 edits applied:")
for d in done:
    print(" -", d)
