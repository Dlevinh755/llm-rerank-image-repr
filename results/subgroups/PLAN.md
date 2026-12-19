# Kế hoạch phân tích theo nhóm (chốt ngày 2026-12-20, trước khi xem bất kỳ kết quả nào theo nhóm)

Đây là phân tích **hậu kiểm**: kết quả tổng thể đã biết trước. Khi chốt kế hoạch này chỉ mới xem phân bố của hai biến chia nhóm, chưa tính
metric nào theo nhóm.

## Cách chia

Cả hai biến chỉ tính từ tập **train**. Ngưỡng là phân vị 1/3 và 2/3 trên toàn bộ user test của từng dataset.
- **Độ phổ biến**: số tương tác trong train của item đúng (item test). Nhóm tail / mid / head.
- **Độ dài lịch sử**: số tương tác của user trong train. Nhóm short / medium / long.

Giá trị là số nguyên nhỏ, nên user có cùng giá trị luôn ở cùng nhóm (x ≤ q1; q1 < x ≤ q2; x > q2). Vì vậy ba nhóm không bằng nhau hẳn.

| Dataset | Biến | Nhóm 1 | Nhóm 2 | Nhóm 3 |
|---|---|---|---|---|
| Beauty (3.773) | phổ biến | tail ≤ 7: 1.370 | mid 8–21: 1.153 | head ≥ 22: 1.250 |
| Beauty | lịch sử | short ≤ 5: 1.510 | medium 6–9: 1.131 | long ≥ 10: 1.132 |
| Sports (10.185) | phổ biến | tail ≤ 7: 3.763 | mid 8–19: 3.048 | head ≥ 20: 3.374 |
| Sports | lịch sử | short ≤ 5: 4.817 | medium 6–7: 2.204 | long ≥ 8: 3.164 |

E5 dùng lại ngưỡng phổ biến của Beauty, áp lên user có item đúng trong top-50.

## So sánh và kiểm định

- Metric: R@10 và NDCG@10 kỳ vọng khi hòa điểm (`llm_rerank/ties.py`). CI 95% bootstrap theo user trong từng nhóm.
- Kiểm định cặp: bootstrap 10.000 lần và Wilcoxon. VBPR dùng bản đủ bias (bản đề xuất cho Bảng 5); bản cũ chỉ báo metric.
- Họ Holm (riêng cho từng metric, gộp cả hai cách chia):
  1. LRURec so với 9 run LLM trên Beauty: 9 × 6 nhóm = 54 phép thử.
  2. CAP, VD so với Text trên Beauty: 2 × 3 cỡ × 6 nhóm = 36.
  3. MGCN và VBPR so với 9 run LLM: 2 × 9 × 6 = 108.
  4. E5, 3 run LLM so với LRURec: 3 × 3 nhóm phổ biến = 9.
  5. Sports 0.6B, CAP và VD so với Text: 2 × 6 = 12.
- Quy ước: "có ý nghĩa" khi **cả hai** kiểm định có p Holm < 0,05. Chỉ một kiểm định đạt thì ghi "không nhất quán".
- Để trả lời "rõ hơn mức trung bình": chênh lệch trong nhóm trừ chênh lệch ở các user còn lại (bootstrap, Holm với cùng các họ trên). Một nhóm có p nhỏ
  còn nhóm khác thì không chưa đủ để nói hai nhóm khác nhau.
- Báo mọi nhóm, mọi phép thử.
