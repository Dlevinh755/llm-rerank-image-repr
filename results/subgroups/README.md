# Phân tích theo nhóm user và item (hậu kiểm)

Chỉ dùng CPU, đọc ranking đã có, không chạy lại model. Cách chia, các họ so sánh và quy tắc kết luận được chốt trong `PLAN.md` và commit
(`4251e1f`) **trước khi** tính bất kỳ metric nào theo nhóm. Đây vẫn là phân tích hậu kiểm, vì kết quả tổng thể đã biết trước.

- Chạy lại: `python scripts/analyze_subgroups.py` (vài phút), rồi `python scripts/check_subgroup_tail.py`.
- Bảng: `tables/subgroups_popularity.tex`, `tables/subgroups_history.tex`. Hình: `figures/subgroups_{popularity,history}.{png,pdf}`
  (trục tung không bắt đầu từ 0).
- Đủ mọi phép thử: `tests.csv` (219 so sánh × 2 metric), `metrics.csv`, `groups.json`.

## Cách chia

Tính từ tập train; ngưỡng là phân vị 1/3 và 2/3 trên user test. User cùng giá trị luôn cùng nhóm, nên các nhóm không bằng nhau hẳn.

| Dataset | Độ phổ biến của item đúng: tail / mid / head | Lịch sử của user: short / medium / long |
|---|---|---|
| Beauty | ≤ 7 / 8–21 / ≥ 22 (1.370 / 1.153 / 1.250 user) | ≤ 5 / 6–9 / ≥ 10 (1.510 / 1.131 / 1.132) |
| Sports | ≤ 7 / 8–19 / ≥ 20 (3.763 / 3.048 / 3.374) | ≤ 5 / 6–7 / ≥ 8 (4.817 / 2.204 / 3.164) |
| E5 (ngưỡng Beauty, item đúng trong top-50) | 237 / 481 / 841 | không chia |

Metric là giá trị kỳ vọng khi hòa điểm. "Có ý nghĩa" = **cả** bootstrap **và** Wilcoxon có p Holm < 0,05. Holm tính trong từng họ, riêng cho từng
metric: LLM–LRURec 54 phép thử, ảnh–Text 36, LLM–MGCN/VBPR 108, E5 9, Sports 12. VBPR là bản đủ bias.

## 1. LLM so với LRURec (Beauty random49)

| Nhóm | LRURec NDCG@10 | 4B Text − LRURec | 4B CAP − LRURec | LRURec R@10 | 4B Text − LRURec | 4B CAP − LRURec |
|---|---|---|---|---|---|---|
| **tail** | 0,328 | **+0,060** [+0,040; +0,081] | **+0,059** [+0,038; +0,080] | 0,564 | **+0,062** [+0,031; +0,094] | **+0,056** [+0,025; +0,087] |
| mid | 0,553 | −0,106 [−0,129; −0,084] | −0,109 [−0,131; −0,086] | 0,801 | −0,093 [−0,121; −0,066] | −0,090 [−0,118; −0,063] |
| head | 0,731 | −0,164 [−0,185; −0,143] | −0,154 [−0,175; −0,134] | 0,894 | −0,072 [−0,094; −0,051] | −0,069 [−0,092; −0,047] |
| short | 0,501 | −0,038 [−0,058; −0,018] | −0,039 [−0,059; −0,019] | 0,715 | −0,010 n.s. | −0,014 n.s. |
| medium | 0,508 | −0,058 [−0,081; −0,037] | −0,049 [−0,071; −0,027] | 0,734 | −0,026 n.s. | −0,026 n.s. |
| long | 0,593 | −0,107 [−0,130; −0,083] | −0,108 [−0,131; −0,084] | 0,798 | −0,060 [−0,089; −0,031] | −0,057 [−0,085; −0,028] |

Mọi ô không ghi n.s. đều có ý nghĩa sau Holm (p bootstrap ≤ 0,011, p Wilcoxon ≤ 0,005).

- **LLM thắng: chỉ ở nhóm tail.** NDCG@10: cả 3 run 4B (VD +0,055) và 1.7B CAP (+0,031). R@10: 4B Text và 4B CAP.
  Không nhất quán: 1.7B Text ở NDCG@10 (+0,028) và 4B VD ở R@10 (+0,046). 1.7B VD và cả ba run 0.6B không hơn ở NDCG@10; 0.6B thua ở R@10.
- **LLM thua: mọi run ở mid và head**, cả hai metric; và mọi run ở cả ba nhóm lịch sử theo NDCG@10.
- **Không khác biệt:** R@10 của cả 3 run 4B ở nhóm short và medium.
- Với 4B, khoảng cách tới LRURec theo NDCG@10 nhỏ nhất ở user lịch sử ngắn (nhỏ hơn các user còn lại 0,039–0,047, p Holm ≤ 0,044) và lớn nhất ở user lịch sử dài.

**Nhóm tail: kiểm tra thêm, làm sau khi đã thấy kết quả** (`tail_check.csv`, không nằm trong họ Holm):

| Item đúng | User | NDCG@10 LRURec / 4B Text | R@10 LRURec / 4B Text |
|---|---|---|---|
| 0 tương tác trong train | 150 | 0,080 / 0,333 | 0,220 / 0,602 |
| 1–7 tương tác | 1.220 | 0,359 / 0,395 (+0,037 [+0,015; +0,059]) | 0,606 / 0,629 (+0,023 [−0,009; +0,056]) |

- LRURec chưa từng học các item có 0 tương tác, nên gần như đoán ngẫu nhiên (ngẫu nhiên: R@10 = 0,20).
- Phần thắng ở **R@10 chủ yếu đến từ 150 item này**. Với item có 1–7 tương tác, chỉ NDCG@10 còn hơn, mức tăng nhỏ. 4B CAP cho cùng bức tranh.
- Nếu phân xử mọi hòa điểm bất lợi cho LLM, 4B vẫn hơn trên toàn nhóm tail (NDCG@10 +0,048, R@10 +0,045 cho Text).

## 2. Ảnh so với Text (Beauty random49)

Trong 36 phép thử mỗi metric, chỉ có hai kết quả có ý nghĩa:
- **Giúp:** 0.6B CAP ở nhóm **head**, NDCG@10 +0,025 [+0,014; +0,037], p Holm 0,007 / <0,001. Nhưng mức này **không** lớn hơn các user còn lại
  một cách có ý nghĩa sau Holm (hơn +0,022, p = 0,079), và R@10 không có ý nghĩa (+0,012).
- **Hại:** 1.7B VD ở nhóm **head**, R@10 −0,037 [−0,054; −0,020], p Holm 0,007 / <0,001. Ở đây khác biệt với các user còn lại có ý nghĩa (−0,043, p = 0,007).

| ΔNDCG@10 so với Text | tail | mid | head | short | medium | long |
|---|---|---|---|---|---|---|
| 0.6B CAP | −0,002 | +0,009 | **+0,025** | +0,007 | +0,016 | +0,008 |
| 0.6B VD | +0,004 | +0,009 | +0,017 | +0,011 | +0,014 | +0,004 |
| 1.7B CAP | +0,003 | +0,009 | −0,002 | +0,003 | +0,004 | +0,002 |
| 1.7B VD | −0,003 | +0,003 | −0,007 | +0,001 | −0,007 | −0,002 |
| 4B CAP | −0,001 | −0,002 | +0,010 | −0,001 | +0,010 | −0,001 |
| 4B VD | −0,006 | −0,001 | +0,001 | −0,001 | −0,001 | −0,004 |

- **Ảnh không giúp ở item ít phổ biến**, nơi ta dễ kỳ vọng ảnh có ích nhất. Phần LLM hơn LRURec ở tail đến từ text.
- Không nhóm lịch sử nào có lợi ích hay tác hại có ý nghĩa, ở cỡ nào cũng vậy.
- Chia nhóm làm mất lực thống kê: mỗi nhóm chỉ còn 1/3 số user và Holm tính trên 36 phép thử. "Không có ý nghĩa" không có nghĩa là bằng 0.

## 3. MGCN và VBPR so với LLM 4B

- Nhóm tail: 4B hơn hẳn cả hai (R@10 0,61–0,63 so với 0,43 và 0,40).
- Nhóm head: MGCN **hơn** 4B (NDCG@10 hơn 0,039–0,049, có ý nghĩa; R@10 có ý nghĩa với Text và VD, không nhất quán với CAP). VBPR ngang 4B.
- Nhóm short: MGCN ngang 4B sau Holm ở cả hai metric. Ở các nhóm còn lại 4B hơn hoặc ngang.
- 0.6B và 1.7B: xem `tests.csv`.

## 4. E5 (ứng viên LRURec, 1.7B, 1.559 user có item đúng trong top-50)

| Nhóm | LRURec NDCG@10 | Text | CAP | VD |
|---|---|---|---|---|
| tail (237) | 0,272 | 0,319 (+0,047, n.s.) | 0,323 (+0,051, n.s.) | 0,301 (+0,029, n.s.) |
| mid (481) | 0,221 | 0,208 (−0,013, n.s.) | 0,228 (+0,007, n.s.) | 0,227 (+0,006, n.s.) |
| head (841) | 0,399 | 0,216 (**−0,183**) | 0,224 (**−0,175**) | 0,225 (**−0,174**) |

- Toàn bộ phần LLM thua LRURec ở E5 nằm ở nhóm **head** (p Holm ≤ 0,002). R@10 cho cùng kết luận.
- Ở tail, LLM cao hơn nhưng không qua Holm (p Holm ≥ 0,11; nhóm chỉ có 237 user). Không được viết là LLM thắng.
- Item đúng lọt vào top-50 của LRURec ở 17% user tail, so với 67% ở head. Nhóm tail ở đây là những ca LRURec đã tìm được, không đại diện cho mọi item tail.

## 5. Sports 0.6B

Ảnh **không giúp ở nhóm nào**. CAP kém Text có ý nghĩa ở cả 6 nhóm, cả hai metric (NDCG@10 từ −0,028 đến −0,033). VD kém có ý nghĩa ở hầu hết các nhóm;
ngoại lệ là mid (cả hai metric n.s.), medium (R@10 n.s.) và long (NDCG@10 không nhất quán). Không nhóm nào khác các user còn lại có ý nghĩa.

## Giới hạn

- Nhóm phổ biến dựa trên **item đúng**, thứ không biết trước lúc phục vụ. Kết quả này giải thích sai số, chưa phải quy tắc chọn model cho từng user.
- LRURec ưu tiên item phổ biến, nên chia theo độ phổ biến của item đúng vốn bất lợi cho nó ở tail và có lợi ở head.
- 1 seed; baseline chỉ có trên Beauty; negative ngẫu nhiên.

## English text for the paper

> **Post hoc subgroup analysis.** After seeing the overall results, we examined whether they vary with the popularity of the held-out item and
> with the length of the user's history. Both are counted on the training split and cut at tertiles of the test users. The groups, comparison
> families and decision rule were fixed before any subgroup metric was computed. We call a difference significant when both the paired bootstrap
> and the Wilcoxon test stay below 0.05 after Holm correction within a family (54 tests per metric for LLM vs. LRURec, 36 for image text vs. text).
>
> *LLM vs. LRURec (Beauty).* LRURec is better for items of medium and high popularity, for every re-ranker. For the least popular third of items
> (at most 7 training interactions), Qwen3-4B is better: NDCG@10 0.388 vs. 0.328 with text (+0.060, 95% CI [0.040, 0.081]) and 0.387 with captions;
> Recall@10 0.626 and 0.619 vs. 0.564. The Recall@10 advantage comes mainly from the 150 users whose held-out item never occurs in training. For items with 1–7
> interactions, an additional check gives +0.037 in NDCG@10 (95% CI [0.015, 0.059]) and no clear difference in Recall@10 (+0.023, [−0.009, 0.056]).
> LRURec has the higher NDCG@10 in all three history-length groups, while the Recall@10 difference to Qwen3-4B is not significant for short and
> medium histories. On LRURec's own candidates, the 1.7B re-rankers lose only on popular items; their higher scores on unpopular items are not significant.
>
> *Image text vs. text.* We found no subgroup with a consistent benefit. Of 36 tests per metric on Beauty, one favours image text (captions at 0.6B for popular
> items, NDCG@10 +0.025, adjusted p = 0.007 bootstrap, <0.001 Wilcoxon) and one favours text alone (visual descriptions at 1.7B for popular items, Recall@10 −0.037). The first
> gain is not significantly larger than the gain for the other users (adjusted p = 0.079). Image text does not help for unpopular items at any model
> size. On Sports, captions are significantly worse than text in all six subgroups, and visual descriptions are never better. Because item popularity is
> defined on the held-out item, these results describe where the models differ and do not give a rule for choosing a model per user.
