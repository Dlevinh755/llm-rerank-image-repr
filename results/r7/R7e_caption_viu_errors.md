# R7(e) — Error audit of BLIP2 captions (CAP) and VIU descriptions (VD)

Plan item E8. CPU only. Data: Beauty, features from the H100 session (`blip2_caption.json`,
`viu_structured.json`, `viu_structured_reduced.json` = the VD fed to the reranker in E1).

## Before using this in the paper

- **Who rated the items.** All 100 items were rated by one annotator: Claude, an LLM assistant, looking at each
  product image and its Amazon metadata. No human rated them. Do one of the following before submission:
  - spot-check part of the sample yourself. The file `r7e_annotations.csv` has every rating with a one-line
    reason, so checking ~20 items takes about 15 minutes. Then replace the annotator sentence below with
    "one author", or
  - keep the sentence that says the ratings came from an LLM.

  Do not describe these ratings as human annotation unless a person has checked them.
- **Scope.** Only Beauty is covered. Sports was not sampled.
- **Image resolution.** Images are the 300-px Amazon thumbnails. Very small print (sizes, claims) is sometimes
  unreadable to any rater. Such fields were judged against the product metadata (title, description).

## Protocol

- **Sample.** 100 items drawn uniformly at random from the 2,142 Beauty items with seed 42
  (`scripts/export_manual_check.py`; sheet and 2×2 image grids from `scripts/e8_sheet.py`).
- **Reference.** For each item, the product image plus its Amazon metadata (title, brand, category path,
  description).
- **What was rated.** Three representations of each item:
  - **CAP**: the BLIP2 caption.
  - **VIU**: the full structured VIU (7 labelled fields).
  - **VD**: the reduced string the reranker actually sees. It is derived deterministically from VIU and keeps
    brand, name, type, size, container and ≤3 claims; it drops category and colours.

  The VD rating follows from the VIU rating: an error counts for VD only if its field survives the reduction
  (`scripts/e8_summarize.py`).
- **Error types.** An item can have several:
  - **TYPE**: wrong product type or category (e.g. "body wash" for a hair serum).
  - **ATTR**: wrong visual attribute (colour, count, container).
  - **TEXT**: misread printed text (brand, product name, size, claim), e.g. "Tekkai" for Fekkai.
    Single-character slips that keep the name recognisable are not counted.
  - **FAB**: fabricated detail, i.e. stated but neither visible nor true of the product. Examples: an invented
    brand, a size that contradicts the pack or listing, a product that is not in the image.
  - **DEGEN**: degenerate output (repetition without content).
- **Severity.**
  - **Major**: the representation asserts a different brand that cannot come from misreading the pack; or it
    puts the item in a different product family (hair / skin / nails / make-up / tools / appliances /
    non-beauty); or it describes a different object in the image (a prop).
  - **Minor**: every other error.
  - The severity rule was fixed during the first 70 items and then re-applied to all of them.

## Results (100 items, 95% Wilson CIs)

| Items with … | CAP (BLIP2) | VIU (structured) | VD (reduced, used in E1) |
|---|---|---|---|
| any error | 41% [32, 51] | 42% [33, 52] | 39% [30, 49] |
| a major error | 7% [3, 14] | 10% [6, 17] | 6% [3, 12] |
| TYPE (items) | 15 | 13 | 9 |
| ATTR | 9 | 2 | 2 |
| TEXT | 6 | 24 | 24 |
| FAB | 11 | 13 | 13 |
| DEGEN | 2 | 0 | 0 |

LaTeX version: `r7e_table.tex`. Full numbers: `r7e_summary.json`. Per-item ratings: `r7e_annotations.csv`.

Other findings:

- **Where VIU errors fall** (number of item-fields with an error): brand 14, size 12, type 10, name 9, claims 7,
  category 6, container 1. The VIU prompt says "Never guess", but VIU still wrote a wrong size on 12 items, mostly
  where the print is not legible at this resolution (e.g. 12 fl oz for a 6 fl oz bottle). Size is not visible at
  all for 57% of Beauty items (`viu_structured_report.json`).
- **How informative CAP is.** 8% of captions name only a generic object ("a bottle of clear liquid"), 51% give
  the product type, and 41% give a brand or product name. CAP's typical error is a wrong product type or a
  wrong visual detail. VIU's typical error is misreading printed text.
- **CAP and VD fail on different items.** Of the items with a major error, 3 are wrong in both CAP and VD, 4 only
  in CAP and 3 only in VD.
- **Pipeline artefact, not a model error.** 26 of 100 VD strings, and 550 of all 2,142 Beauty VD strings
  (25.7%), contain the literal text `- Unknown`. The "no readable claims" placeholder leaks through the claim
  filter of the reduction. It is not counted as an error above. It is constant across E1 runs, so it does not
  bias the comparison between modes, but it should be mentioned or fixed in a later revision.

## Text for the paper

> **Quality of the image-derived descriptions.** To quantify how often the image-derived text is wrong, we
> audited 100 Beauty items drawn uniformly at random (seed 42). For each item, the BLIP2 caption (CAP), the
> structured VIU output and the reduced VIU string actually given to the reranker (VD) were compared with the
> product image and its Amazon metadata. Errors were classified as wrong product type, wrong visual attribute,
> misread printed text, fabricated detail or degenerate output. An error was called major when the description
> named a different brand that could not come from misreading the pack, placed the item in a different product
> family, or described another object in the image. CAP contained at least one error for 41% of the items
> (95% CI 32–51%) and VD for 39% (30–49%), but most errors were minor: a major error occurred in 7% (3–14%) of
> captions and 6% (3–12%) of VD strings. The two sources fail differently. Caption errors are mostly wrong
> product types or visual details (e.g. a cuticle pusher captioned as "a silver screwdriver"). VD errors are
> mostly misread or guessed pack text: brands, product names and, despite the prompt's instruction not to
> guess, sizes. Only 3 of the 100 items carry a major error in both CAP and VD. Image-derived descriptions are
> therefore a noisy complement to the item text rather than a reliable substitute, which is consistent with
> the small differences between the Text, CAP and VD modes in Table X. *[Annotation was carried out by
> {one author / an LLM assistant (Claude), spot-checked by one author on N items}; the audit covers Beauty
> only.]*

## Reply to the reviewer (R7(e))

> We thank the reviewer for this suggestion. We added an error audit of the image-derived descriptions
> (Section X, Table Y). On 100 randomly sampled Beauty items, 41% of BLIP2 captions and 39% of the VIU
> descriptions used by the reranker contain at least one error with respect to the product image and
> metadata. Major errors are rare: 7% for captions and 6% for VIU, where a major error is a wrong brand, a wrong
> product family or a description of another object. Caption errors are mainly wrong product types and visual
> details. VIU errors are mainly misread or guessed pack text (brand, name, size). The two kinds of errors
> rarely affect the same item. We discuss how this noise limits the gains from the image modes, and we release
> the per-item annotations together with the code.

## Reproduce

```
python scripts/export_manual_check.py --viu-version structured --out outputs/e8/e8_sample_beauty.csv
python scripts/e8_sheet.py          # sheet.jsonl + image grids in outputs/e8/
python scripts/e8_summarize.py      # reads results/r7/r7e_annotations_raw.txt
```
