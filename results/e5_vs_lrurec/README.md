# Việc 2: E5 so với thứ tự gốc của LRURec

Chỉ dùng CPU. Thứ tự LRURec được dựng lại từ checkpoint đã lưu (`lrurec_model.pt`, đúng model đã sinh `test_lrurec50.jsonl`). Đã kiểm tra:
top-50 dựng lại **trùng khớp tập ứng viên của cả 3.773 user**. Ba run LLM dùng đúng các ứng viên đó. LRURec không có hòa điểm ở item đúng.

- Chạy lại: `python scripts/compare_e5_lrurec.py`.
- Kết quả: `summary.json`, `paired_tests.csv` (6 metric), `tables/`.
- Item đúng ngoài top-50 tính là trượt. Mức trần: 1.559 / 3.773 = 0,4132.

## Toàn bộ 3.773 user (metric kỳ vọng khi hòa)

| Thứ tự | R@1 | R@5 | R@10 | R@20 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|---|---|
| **LRURec gốc** | **0,0716** | **0,1619** | 0,2163 | 0,2926 | **0,1342** | **0,1534** |
| 1.7B Text | 0,0397 | 0,1142 | 0,1691 | 0,2491 | 0,0946 | 0,1147 |
| 1.7B CAP | 0,0445 | 0,1198 | 0,1753 | 0,2499 | 0,0993 | 0,1181 |
| 1.7B VD | 0,0432 | 0,1141 | 0,1749 | 0,2521 | 0,0979 | 0,1173 |
| RRF LRURec + Text (hậu kiểm) | 0,0588 | 0,1556 | 0,2123 | 0,3019 | 0,1256 | 0,1481 |
| RRF LRURec + CAP (hậu kiểm) | 0,0594 | 0,1557 | 0,2187 | 0,3008 | 0,1280 | 0,1489 |
| RRF LRURec + VD (hậu kiểm) | 0,0603 | 0,1570 | 0,2128 | 0,3008 | 0,1271 | 0,1493 |

## LLM trừ LRURec

| | ΔNDCG@10 [95% CI] | ΔR@10 [95% CI] |
|---|---|---|
| Text | −0,0396 [−0,0484; −0,0304] | −0,0472 [−0,0602; −0,0336] |
| CAP | −0,0349 [−0,0439; −0,0259] | −0,0410 [−0,0537; −0,0278] |
| VD | −0,0363 [−0,0451; −0,0271] | −0,0414 [−0,0543; −0,0283] |

Mọi p sau Holm < 0,001, ở cả 6 metric và cả hai kiểm định. Nếu phân xử mọi hòa điểm có lợi cho LLM thì LLM vẫn kém (ΔNDCG@10 từ −0,030 đến −0,035).

**Kết luận: xếp lại bằng LLM 1.7B làm thứ tự của LRURec kém đi**, khoảng 26–30% NDCG@10. LLM vẫn hơn xáo ngẫu nhiên 50 ứng viên
(khi đó R@10 = 0,083, NDCG@10 = 0,038), tức là có tín hiệu nhưng yếu hơn LRURec.

## Chỉ 1.559 user có item đúng trong 50 ứng viên

| Thứ tự | R@1 | R@5 | R@10 | R@20 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|---|---|
| **LRURec gốc** | 0,1732 | 0,3919 | 0,5234 | 0,7081 | 0,3248 | 0,3712 |
| 1.7B Text | 0,0962 | 0,2764 | 0,4093 | 0,6029 | 0,2291 | 0,2775 |
| 1.7B CAP | 0,1078 | 0,2899 | 0,4242 | 0,6049 | 0,2403 | 0,2858 |
| 1.7B VD | 0,1044 | 0,2761 | 0,4233 | 0,6100 | 0,2370 | 0,2840 |

User trượt đóng góp 0 cho mọi phương pháp, nên tập con này chỉ phóng to số lên 1 / 0,4132 lần; kết luận giống hệt.

## RRF (phân tích hậu kiểm, k = 60, không tinh chỉnh)

Các ứng viên LLM cho bằng điểm nhận thứ hạng trung bình của nhóm.

- Hơn rõ **từng run LLM**: ΔNDCG@10 từ +0,029 đến +0,031, p Holm ≤ 0,0012.
- **Không hơn LRURec.** NDCG@10 thấp hơn 0,006–0,009 (p Holm: bootstrap 0,02–0,06, Wilcoxon 0,09–0,16). R@1 thấp hơn 0,011–0,013, có ý nghĩa.
  R@10 không khác. R@20 cao hơn 0,008–0,009 nhưng không có ý nghĩa sau Holm (p ≥ 0,097).

## Lưu ý khi viết

- Adapter được huấn luyện với 49 negative ngẫu nhiên, không phải với ứng viên của LRURec. E5 vì vậy đo khả năng chuyển sang ứng viên khó,
  chưa phải mức tốt nhất của LLM nếu huấn luyện trên chính các ứng viên đó.
- Ứng viên đưa vào LLM đã được xáo, nên LLM không biết thứ tự của LRURec.
- Bảng E5 cũ (`main_beauty_lrurec50.tex`) không có dòng LRURec. Nên thêm, vì nếu không người đọc không thấy LLM kém thứ tự đầu vào.

## English text for the paper

> **Re-ranking LRURec candidates.** On the top-50 lists retrieved by LRURec (the held-out item is present for 41.3% of users, and the other
> users count as misses), the 1.7B re-rankers do not improve on the retriever's own order. LRURec reaches NDCG@10 0.134 and Recall@10 0.216,
> against 0.095–0.099 and 0.169–0.175 for the three LLM variants. All paired differences favour LRURec (NDCG@10 −0.035 to −0.040, Holm-adjusted
> p < 0.001). The re-rankers were fine-tuned with random negatives and do not see the retriever's order, so this setting measures transfer to
> harder candidates. In a post hoc analysis, reciprocal rank fusion (k = 60, not tuned) improves on every LLM run but not on LRURec (NDCG@10
> 0.126–0.128 vs. 0.134).
