# R7(h) — Qualitative examples (Beauty)

CPU only. Data: `rankings.jsonl` of the nine E1 runs on Beauty (Qwen3 0.6B / 1.7B / 4B × Text / CAP / VD, random49
candidates, seed 42, H100). Script: `scripts/r7h_examples.py`. Raw dump of every example: `r7h_examples_data.md`.
Counts: `r7h_pools.json`.

How the modes differ in the prompt: in CAP and VD the item text is kept and the caption or VD string is
appended to it in brackets, for the history items and for the candidates alike. So any difference between
modes comes only from the added image-derived text.

## Selection rule (fixed before looking at any example)

Ranks are 1-based, out of 50 candidates, at Qwen3-0.6B. That is the size where the image modes change rankings
most (main table).

- **image-helps**: Text ranks the target at 10 or worse, while **both** CAP and VD rank it in the top 3.
- **text-helps**: Text ranks the target in the top 3, while **both** CAP and VD rank it at 10 or worse.

From each pool, 3 users were drawn with `random.Random(42)`. None were picked by hand.

## How rare these cases are

| Qwen3 size | CAP vs Text: better / tie / worse | VD vs Text: better / tie / worse |
|---|---|---|
| 0.6B | 39.7% / 26.0% / 34.3% | 39.1% / 26.9% / 34.0% |
| 1.7B | 34.9% / 31.8% / 33.4% | 35.0% / 28.8% / 36.2% |
| 4B | 31.5% / 37.6% / 31.0% | 30.4% / 37.6% / 32.0% |

(Share of the 3,773 test users for whom the target's rank is better, equal or worse than under Text.)

- The strong disagreements defined above are rare: 14 users (0.37%) for image-helps and 11 (0.29%) for
  text-helps.
- They are also unstable. At 1.7B the same pattern holds for 1 of the 14 image-helps users and 0 of the 11
  text-helps users. At 4B it holds for none.
- Most large rank swaps at 0.6B therefore reflect the small model's sensitivity to the extra text, not a
  systematic advantage of one representation.

## Examples

Abbreviations: T = Text, C = CAP, V = VD. Ranks are given as T/C/V for each model size. Item titles are shortened.

| # | user | pool | 0.6B T/C/V | 1.7B T/C/V | 4B T/C/V | target | what the image text adds |
|---|---|---|---|---|---|---|---|
| 1 | 2790 | image-helps | 11 / 1 / 1 | 1 / 1 / 2 | 5 / 4 / 5 | Gelish gel polish "A Mint of Spring" | product form missing from the text |
| 2 | 1029 | image-helps | 11 / 1 / 2 | 1 / 1 / 2 | 3 / 1 / 3 | Suave Kids hairspray | "spray" form shared with a history item |
| 3 | 990 | image-helps | 11 / 3 / 2 | 2 / 1 / 2 | 1 / 1 / 1 | Bundle Monster stamping-plate case | nothing decisive (sensitivity) |
| 4 | 3321 | text-helps | 3 / 10 / 19 | 1 / 1 / 2 | 1 / 3 / 2 | OPI Matte Top Coat | wrong captions of history items |
| 5 | 703 | text-helps | 3 / 30 / 16 | 39 / 16 / 17 | 30 / 35 / 34 | Not Your Mother's dry shampoo | Text's good rank does not survive at larger sizes |
| 6 | 272 | text-helps | 3 / 18 / 13 | 4 / 2 / 3 | 3 / 4 / 4 | Nivea Men face wash | caption error in the history, otherwise unclear |

### 1. User 2790: the image adds the product form (image-helps)

- **History.** Gelish gel polish; a UV nail lamp; Gelish base/top coat set; nail glitter; anti-UV gloves.
  The user is building a gel-manicure kit.
- **Target.** "gelish a mint of spring 467 2013 … this item is non returnable". The item text never says it is
  a gel polish.
- **What the image text adds.** CAP gives "a bottle of gelish nail polish", the same caption as the Gelish
  polish in the history. VD gives "gelish | Gel polish | bottle".
- **Ranks.** With Text, 0.6B ranks a nail-art brush set first and the target 11th. With CAP and VD the target is
  ranked 1st.

This is the clearest case of the image filling a gap in a poor item text. At 1.7B, Text already ranks the
target 1st.

### 2. User 1029: the shared "spray" form (image-helps)

- **History.** Kids' sunscreen, a curl milk, *Motions Straight Finish Sealer*, a leave-in conditioner, a flat
  iron.
- **Target.** Suave Kids hairspray.
- **What the image text adds.** The text "motions straight finish sealer 3 3 ounce" does not say the sealer is
  a spray. Its CAP is "a bottle of heat styled hair spray" and its VD type is "Spray". The target's CAP is "a
  bottle of hair spray" and its VD is "… | Spray | 7floz".
- **Ranks.** With Text, 0.6B prefers another *Just For Me* hair-milk product (same brand as a history item) and
  ranks the target 11th. With CAP and VD it ranks the target 1st and 2nd.

The image representations expose a product form that history item and target share.

### 3. User 990: no clear cause (image-helps)

- **History.** Nail-art accessories (Bundle Monster stamping plates, a buffer, a brush kit, striping tape).
- **Target.** A zippered case for stamping plates.
- **What the image text adds.** CAP is vague ("four different pictures of a black case…") and VD is
  "Organizer with compartments | pouch".
- **Ranks.** All three 0.6B modes put the same striping-tape item first. The target moves from 11th (Text) to 2nd
  and 3rd. At 1.7B and 4B all modes rank it 1st or 2nd.

We see no information in CAP or VD that explains the gain. The example shows how sensitive the small model is
to extra tokens, not a benefit of the image.

### 4. User 3321: caption errors in the history hurt (text-helps)

- **History.** Vegetable glycerine, glass nail files, Seche Vite top coat, Seche Restore thinner, NYX eyebrow
  pencil.
- **Target.** OPI Matte Top Coat, a natural continuation of the top-coat purchases.
- **What the image text gets wrong.** Two history captions are wrong:
  - the glass nail files become "a set of four colorful toothbrushes with the word 'chilly'";
  - the eyebrow pencil becomes "a pair of black and white sunglasses". VD calls it a "Pen".

  We checked both against the images.
- **Ranks.** With these errors the 0.6B ranks of the target drop from 3 (Text) to 10 (CAP) and 19 (VD). At 1.7B
  and 4B all modes rank it 1st to 3rd.

This connects to R7(e): wrong descriptions of *history* items can distort the user profile that a small
reranker builds.

### 5. User 703: Text's advantage is not stable (text-helps)

- **History.** Mixed: leave-in conditioner, SPF 70 sunblock, face wash, a brush set, nail-polish thinner.
- **Target.** A dry shampoo.
- **Ranks.** Text puts it 3rd at 0.6B but 39th at 1.7B and 30th at 4B. CAP and VD rank it 16th to 35th at every
  size.
- **What the image text gets wrong.** CAP calls the target "clean and clear shampoo" and drops "dry". VD is
  correct ("Dry shampoo").

With such a heterogeneous history, the good Text rank at 0.6B looks like chance rather than evidence that the
text is better.

### 6. User 272: unclear cause (text-helps)

- **History.** Five face washes and scrubs (Clearasil, Biore, Axe).
- **Target.** Nivea Men Sensitive Face Wash.
- **What the image text adds.** CAP and VD describe the target correctly ("nivea men sensitive face wash"). The
  only error is in the history: CAP calls the Axe *face* wash a "body wash".
- **Ranks.** The 0.6B CAP and VD runs rank the target 18th and 13th, behind a Biore pore-strip item or RoC
  resurfacing disks. At 1.7B they rank it 2nd and 3rd, slightly better than Text (4th).

We do not see a convincing explanation beyond the small model's sensitivity.

## Text for the paper

> **Qualitative examples.** Table Z shows six Beauty users chosen by a fixed rule. In three of them, Qwen3-0.6B
> ranks the held-out item 10th or worse with Text but in the top 3 with both CAP and VD. In the other three the
> opposite holds. Users were drawn at random (seed 42) from each pool. Such strong disagreements are rare (14
> and 11 of 3,773 users) and almost never persist at 1.7B or 4B (1 of 25 users at 1.7B, none at 4B). The image
> modes help when the item text omits what the image shows. For example, the title "gelish a mint of spring 467
> 2013" never states that the product is a gel polish, while CAP ("a bottle of gelish nail polish") and VD
> ("Gel polish") make it match the user's earlier Gelish purchases. Similarly, both modes reveal that a "straight
> finish sealer" in the history and the target hairspray share the same spray form. They hurt when
> descriptions of *history* items are wrong: glass nail files captioned as "colorful toothbrushes" and an
> eyebrow pencil captioned as "sunglasses" push the next top coat from rank 3 to ranks 10 and 19. For the
> remaining cases we find no decisive content difference, and the swap disappears at larger model sizes. This
> indicates that part of the per-user variation at 0.6B is sensitivity to the added tokens rather than
> information from the image.

## Reply to the reviewer (R7(h))

> Following the reviewer's suggestion, we added qualitative examples (Section X, Table Z). To avoid
> cherry-picking, we defined two pools with a fixed rule and drew three users at random from each:
> (i) image modes rank the held-out item in the top 3 while Text ranks it 10th or worse; (ii) the reverse. The
> examples show when visual information helps: when the item text omits the product type or form, which the
> caption or VIU description supplies. They also show when it hurts: when the caption of a *history* item is
> wrong. We also report that such disagreements are rare (<0.4% of users) and mostly vanish with larger models.
> This is consistent with the small average differences in Table X.
