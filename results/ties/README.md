# Việc 1: xử lý hòa điểm

Chỉ dùng CPU, đọc lại `rankings.jsonl`, không chạy lại model. Bảng cũ giữ nguyên.

- Code: `src/llm_rerank/ties.py`, `scripts/analyze_ties.py`, test ở `tests/test_ties.py`.
- Chạy lại: `python scripts/analyze_ties.py` (khoảng 2,5 phút).
- Kết quả: `runs.csv`, `runs.json` (mọi run, K = 1/5/10/20, số cũ / kỳ vọng / bi quan / lạc quan), `paired_tests.csv`
  (kiểm định cũ và mới), `tables/*_ties.tex` (cũng được ghi vào `outputs/tables/`).

## Dữ liệu và cách phân xử cũ

- `rankings.jsonl` có **đủ điểm của 50 ứng viên** cho mọi user, ở mọi run; không có NaN.
- Cách cũ (`score.rank_of_target`): sắp xếp giảm dần bằng stable sort. Khi hòa, ứng viên **đứng trước trong prompt** thắng.
  Thứ tự ứng viên đã được xáo ngẫu nhiên nên cách này không thiên lệch. Nhưng nó chỉ là **một lần bốc thăm**, nên thêm nhiễu
  vào từng user và vào kiểm định cặp.
- Nguyên nhân hòa: logit ở bf16, hiệu điểm chỉ nhận các bước 0,0625 hoặc 0,125. Mỗi user chỉ có khoảng 18–28 mức điểm khác nhau
  trên 50 ứng viên. Đây là hòa thật trong output của model, không phải do làm tròn khi ghi file (tính lại từ file ra đúng 100% thứ hạng cũ).

## Tỉ lệ user có hòa điểm ở item đúng

R@10 và NDCG@10: số cũ → kỳ vọng [bi quan, lạc quan].

| Run | User hòa | R@10 | NDCG@10 |
|---|---|---|---|
| Beauty 0.6B Text | 56,6% | 0,5303 → 0,5346 [0,5171; 0,5547] | 0,3549 → 0,3566 [0,3442; 0,3707] |
| Beauty 0.6B CAP | 55,3% | 0,5492 → 0,5493 [0,5349; 0,5643] | 0,3663 → 0,3670 [0,3551; 0,3797] |
| Beauty 0.6B VD | 53,9% | 0,5431 → 0,5419 [0,5237; 0,5603] | 0,3676 → 0,3664 [0,3550; 0,3786] |
| Beauty 1.7B Text | 47,9% | 0,6332 → 0,6328 [0,6186; 0,6478] | 0,4148 → 0,4140 [0,4020; 0,4267] |
| Beauty 1.7B CAP | 44,3% | 0,6345 → 0,6349 [0,6250; 0,6448] | 0,4169 → 0,4169 [0,4069; 0,4272] |
| Beauty 1.7B VD | 50,9% | 0,6236 → 0,6244 [0,6091; 0,6411] | 0,4119 → 0,4115 [0,3995; 0,4246] |
| Beauty 4B Text | 42,9% | 0,7161 → 0,7158 [0,7037; 0,7286] | 0,4662 → 0,4655 [0,4525; 0,4794] |
| Beauty 4B CAP | 42,9% | 0,7159 → 0,7152 [0,7037; 0,7273] | 0,4673 → 0,4676 [0,4541; 0,4819] |
| Beauty 4B VD | 41,9% | 0,7108 → 0,7106 [0,6986; 0,7233] | 0,4642 → 0,4637 [0,4518; 0,4764] |
| Sports 0.6B Text | 62,0% | 0,5304 → 0,5293 [0,5092; 0,5509] | 0,3296 → 0,3292 [0,3157; 0,3438] |
| Sports 0.6B CAP | 67,1% | 0,4793 → 0,4775 [0,4564; 0,5029] | 0,2994 → 0,2989 [0,2856; 0,3144] |
| Sports 0.6B VD | 63,2% | 0,5087 → 0,5097 [0,4889; 0,5325] | 0,3196 → 0,3194 [0,3061; 0,3341] |
| E5 1.7B Text (*) | 64,0% | 0,1678 → 0,1691 [0,1646; 0,1744] | 0,0941 → 0,0946 [0,0906; 0,0991] |
| E5 1.7B CAP (*) | 58,0% | 0,1755 → 0,1753 [0,1680; 0,1821] | 0,0993 → 0,0993 [0,0947; 0,1040] |
| E5 1.7B VD (*) | 63,8% | 0,1744 → 0,1749 [0,1688; 0,1821] | 0,0974 → 0,0979 [0,0942; 0,1023] |
| E2 VD len-matched | 55,0% | 0,5534 → 0,5512 [0,5341; 0,5701] | 0,3726 → 0,3723 [0,3603; 0,3856] |
| E3 VD sentence_v1 | 50,6% | 0,5574 → 0,5569 [0,5428; 0,5730] | 0,3730 → 0,3727 [0,3624; 0,3842] |
| E3 VD structured | 55,0% | 0,5561 → 0,5563 [0,5364; 0,5773] | 0,3765 → 0,3760 [0,3629; 0,3904] |
| E4 VD fields | 52,4% | 0,5592 → 0,5557 [0,5399; 0,5730] | 0,3799 → 0,3785 [0,3669; 0,3912] |
| R3-x1 Text fields | 54,0% | 0,5521 → 0,5510 [0,5370; 0,5669] | 0,3674 → 0,3666 [0,3552; 0,3792] |
| R3-x1 CAP fields | 55,7% | 0,5539 → 0,5518 [0,5375; 0,5667] | 0,3756 → 0,3740 [0,3631; 0,3857] |

(*) E5: tỉ lệ tính trên 1.559 user có item đúng trong top-50.

**Baseline.** LRURec, VBPR, MMGCN, MGCN không có hòa điểm ở item đúng. Popularity hòa 56,0% (đếm số nguyên): R@10 vẫn là 0,2854
[0,2796; 0,2913]. Random có 1 user và VIP5 có 2,8% user hòa, đều do làm tròn 5 chữ số khi ghi file; R@10 của VIP5 đổi không quá 0,0002.

Hai cận là trường hợp cực đoan cho **từng run riêng lẻ**; độ rộng của chúng (tới ±0,02) lớn hơn nhiều chênh lệch giữa các mode.
Đây không phải khoảng tin cậy.

## Kiểm định cặp

Bootstrap 10.000 lần và Wilcoxon trên giá trị kỳ vọng theo user. Holm tính trong từng bảng, riêng cho từng metric. Bootstrap có độ phân
giải 0,0002 nên p = 0 được ghi là 0,0002 (bảng cũ ghi 0,0000). p dưới đây viết theo thứ tự bootstrap / Wilcoxon.

| So sánh | Metric | Δ cũ | p cũ | Δ mới [95% CI] | p mới | p Holm |
|---|---|---|---|---|---|---|
| 0.6B CAP − Text | NDCG@10 | +0,0114 | <0,001 / 0,001 | +0,0103 [+0,0041; +0,0166] | 0,001 / 0,002 | 0,005 / 0,020 |
| 0.6B CAP − Text | R@10 | +0,0188 | 0,001 / 0,001 | +0,0147 [+0,0046; +0,0249] | 0,005 / 0,006 | 0,043 / 0,054 |
| 0.6B VD − Text | NDCG@10 | +0,0127 | <0,001 / <0,001 | +0,0098 [+0,0035; +0,0161] | 0,001 / 0,003 | 0,011 / 0,026 |
| 0.6B VD − Text | R@10 | +0,0127 | 0,024 / 0,024 | +0,0074 [−0,0030; +0,0179] | 0,157 / 0,130 | 0,941 / 0,778 |
| E5 1.7B CAP − Text | NDCG@10 | +0,0052 | 0,007 / 0,012 | +0,0046 [+0,0010; +0,0082] | 0,012 / 0,044 | 0,035 / 0,131 |
| E2 len-matched − main | NDCG@10 | +0,0050 | 0,089 / 0,101 | +0,0059 [+0,0004; +0,0114] | 0,038 / 0,033 | (1 phép thử) |
| E3 sentence_v1 − main | NDCG@10 | +0,0054 | 0,114 / 0,112 | +0,0063 [−0,0002; +0,0128] | 0,059 / 0,040 | 0,059 / 0,040 |
| E3 structured − main | NDCG@10 | +0,0089 | 0,006 / 0,001 | +0,0096 [+0,0038; +0,0155] | 0,001 / <0,001 | 0,002 / <0,001 |
| E4 VD fields − main | NDCG@10 | +0,0123 | <0,001 / <0,001 | +0,0121 [+0,0066; +0,0176] | <0,001 / <0,001 | (1 phép thử) |
| R3-x1 Text fields − main | NDCG@10 | +0,0126 | <0,001 / <0,001 | +0,0100 [+0,0044; +0,0154] | 0,001 / <0,001 | (1 phép thử) |
| R3-x1 CAP fields − main | NDCG@10 | +0,0093 | 0,001 / 0,002 | +0,0070 [+0,0019; +0,0121] | 0,008 / 0,017 | (1 phép thử) |
| Sports 0.6B CAP − Text | NDCG@10 | −0,0302 | <0,001 / <0,001 | −0,0303 [−0,0342; −0,0263] | <0,001 / <0,001 | <0,001 / <0,001 |
| Sports 0.6B VD − Text | NDCG@10 | −0,0100 | <0,001 / <0,001 | −0,0097 [−0,0134; −0,0061] | <0,001 / <0,001 | <0,001 / <0,001 |

Ở 1.7B và 4B trên Beauty (random49), không so sánh nào có ý nghĩa sau Holm, như cũ. Mọi dòng khác nằm trong `paired_tests.csv`.

## Trả lời

**Lợi ích của ảnh ở 0.6B (Beauty) còn có ý nghĩa không?**
- NDCG@10: **còn**, cho cả CAP và VD, cả hai kiểm định, sau Holm. Mức tăng nhỏ đi: CAP 0,0114 → 0,0103, VD 0,0127 → 0,0098.
- R@10: CAP ở **ranh giới** (Holm 0,043 theo bootstrap, 0,054 theo Wilcoxon). VD **không còn** (p = 0,157 / 0,130 khi chưa hiệu chỉnh).
- Trên Sports, ảnh vẫn làm kết quả kém đi, rõ ràng như cũ. Vậy lợi ích ở 0.6B chỉ có trên Beauty, và chỉ với 1 seed.

**Kết luận nào bị đổi?**
1. 0.6B VD so với Text theo R@10: từ có ý nghĩa thành không. Bảng cũ chỉ in ΔR@10 = +0,0127, không in p; nay là +0,0074, n.s.
2. E5 CAP so với Text (NDCG@10): từ có ý nghĩa ở cả hai kiểm định thành **không nhất quán** (Holm 0,035 / 0,131). Không nên coi là kết luận chắc.
3. E2 (cắt VD bằng độ dài caption): từ không có ý nghĩa thành p = 0,038 / 0,033. E3 sentence_v1 lên ranh giới (0,059 / 0,040).
   Nếu gộp 6 phép thử E2–E4 và R3-x1 vào một họ Holm thì cả hai **không** qua (0,077 / 0,066); structured, VD fields và Text fields vẫn qua;
   CAP fields ở ranh giới (0,025 / 0,051).
4. Thứ tự CAP/VD theo NDCG@10 ở 0.6B đảo lại (0,3670 so với 0,3664), nhưng chênh lệch không có ý nghĩa, cả cũ lẫn mới.
5. Bảng theo độ dài prompt, 0.6B VD − Text (NDCG@10): nhóm short mất ý nghĩa (p 0,024 → 0,217), nhóm long cũng vậy (0,031 → 0,062).
   Sau Holm, trên Beauty chỉ còn 0.6B/long CAP tăng, và 4B/medium VD **giảm** (cả R@10 và NDCG@10).

Không đổi: Sports, mọi so sánh với baseline (4B CAP thua LRURec ngay cả ở cận lạc quan: 0,7273 so với 0,7456), thứ hạng các phương pháp,
và 6 ví dụ định tính R7(h) (các ca đó vẫn lệch lớn dù phân xử hòa kiểu nào).

**Lưu ý.** Tính kỳ vọng khử nhiễu bốc thăm, nhưng không khôi phục được thông tin mất do bf16. Nếu sau này chạy lại, nên tính logit của
lớp cuối bằng float32.

## English text for the paper

> **Ties.** Candidate scores are read from half-precision (bf16) logits, so the target item often has exactly the same score as other
> candidates: this happens for 42–57% of users on Beauty and 62–67% on Sports. Instead of letting the candidate order decide, we report the
> exact expectation of each metric under uniformly random tie-breaking. If b candidates score strictly higher than the target and t
> candidates tie with it, the target's rank is uniform on b+1, …, b+t+1. All tests are computed on these expected per-user values (paired
> bootstrap with 10,000 resamples, and Wilcoxon signed-rank), with Holm correction within each table. LRURec, VBPR, MMGCN and MGCN have no
> ties at the target.
>
> **Effect of image text.** On Beauty with Qwen3-0.6B, captions and visual descriptions raise NDCG@10 over text alone by 0.010 (95% CI
> [0.004, 0.017] and [0.004, 0.016]; Holm-adjusted p ≤ 0.026 for both tests). For Recall@10 the gain is borderline for captions (+0.015,
> adjusted p = 0.043 bootstrap, 0.054 Wilcoxon) and not significant for visual descriptions (+0.007, p = 0.16). No gain is significant at
> 1.7B or 4B. On Sports, both image representations significantly lower accuracy at 0.6B (NDCG@10 −0.030 and −0.010).
