"""Estimated hours per machine of the rerun queues (CPU, prints Markdown). Measured on the RTX 5090 (session of 19-20 Dec 2026):
0.6B Text / CAP / VD train and score seconds, 4B Text, the 4B Sports CAP pilot (1.60 samples/s on the longest prompts), VIP5 (2313 s).
Everything else is scaled from the matching H100 run and can be off by 20-30%. Usage: python scripts/estimate_rerun.py"""
N = {"beauty": 3773, "sports": 10185}
# seconds per training epoch and per scoring pass on Beauty (3,773 users)
TRAIN = {("0.6B", "text"): 274, ("0.6B", "caption"): 348, ("0.6B", "viu"): 447, ("4B", "text"): 1513}
SCORE = {("0.6B", "text"): 168, ("0.6B", "caption"): 242, ("0.6B", "viu"): 341, ("4B", "text"): 643}
H_TRAIN = {("1.7B", "text"): 419, ("1.7B", "caption"): 492, ("1.7B", "viu"): 605, ("4B", "text"): 778, ("4B", "caption"): 963, ("4B", "viu"): 1212}
H_SCORE = {("1.7B", "text"): 152, ("1.7B", "caption"): 207, ("1.7B", "viu"): 277, ("4B", "text"): 351, ("4B", "caption"): 477, ("4B", "viu"): 649}
for m in ("caption", "viu"):                                    # 4B: 5090/H100 ratio of 4B Text
    TRAIN["4B", m] = H_TRAIN["4B", m] * 1513 / 778
    SCORE["4B", m] = H_SCORE["4B", m] * 643 / 351
for m in ("text", "caption", "viu"):                            # 1.7B: not measured; H100 train time x 1.3 (between 0.6B and 4B)
    TRAIN["1.7B", m] = H_TRAIN["1.7B", m] * 1.3
    SCORE["1.7B", m] = H_SCORE["1.7B", m] * 1.83
LOAD = 90                                                       # model load, tokenisation, HF push


def run(size, mode, epochs, ds="beauty", k_tr=1.0, k_sc=1.0):
    """epochs x (train + val) + one test pass. epochs = 0: scoring only."""
    r = N[ds] / N["beauty"] * (1.05 if ds == "sports" else 1.0)  # Sports CAP prompts are about 5% longer
    return (epochs * (TRAIN[size, mode] * k_tr + SCORE[size, mode] * k_sc) + SCORE[size, mode] * k_sc) * r + LOAD


E24_A = [run("0.6B", "viu", 4, k_tr=418 / 449, k_sc=159 / 182), run("0.6B", "viu", 4, k_tr=416 / 449, k_sc=136 / 182)]   # sentence_v1, len-matched
E24_D = [run("0.6B", "viu", 4, k_tr=545 / 449, k_sc=271 / 182), run("0.6B", "viu", 4, k_tr=454 / 449, k_sc=187 / 182)]   # full structured, fields
SETUP = 900
M3, SP = ("text", "caption", "viu"), [run("0.6B", m, 3, "sports") for m in ("text", "caption")]
Q = {
    "A": [run("4B", "caption", 3, "sports")] + E24_A,
    "B": [run("4B", m, 3) for m in M3] + [2313 + LOAD],
    "C": [run("1.7B", m, 3) for m in M3] + [run("1.7B", m, 0) for m in M3] + SP,
    "C (1.7B ceiling 4)": [run("1.7B", "text", 3)] + [run("1.7B", m, 4) for m in M3] + [run("1.7B", m, 0) for m in M3] + SP,
    "D": [200] + [run("0.6B", m, 4) for m in M3] + [run("0.6B", m, 4) for m in ("text", "caption")] * 2
         + [run(s, m, 0) for s in ("0.6B", "1.7B", "4B") for m in ("text", "caption")] + E24_D,
}
if __name__ == "__main__":
    print("| Machine | Hours | USD (0.54/h) | Hours +30% | per job (h) |\n|---|---|---|---|---|")
    for k, v in Q.items():
        h = (sum(v) + SETUP) / 3600
        print(f"| {k} | {h:.1f} | {h * .54:.2f} | {h * 1.3:.1f} | {', '.join(f'{x / 3600:.2f}' for x in v)} |")
    print(f"\nLimit: {7 / .54:.2f} h per machine (7 USD), jobs are cut 0.25 h earlier.")
