# Phiên RTX 5090, 19–20/12/2026

GPU: RTX 5090 32 GB (Vast.ai). Mã: nhánh `claude/rtx5090`. Mọi metric là kỳ vọng khi hòa điểm được phá ngẫu nhiên
(`llm_rerank/ties.py`). Bảng đầy đủ: `tables.md`, `tables.json` (tạo lại bằng `python scripts/report_5090.py`).

## Kết luận chính

1. **1 epoch là chưa đủ.** 0.6B tốt nhất trên val ở epoch 5 (cả Text và CAP). 4B Text tăng mạnh ở epoch 2
   (test NDCG@10 +0.0269, p Holm 0.0008); epoch 3 và 4 chỉ tăng +0.0041 và +0.0033, đều không có ý nghĩa thống kê.
2. **CAP hơn Text ở 0.6B trên Beauty tại mọi epoch** về NDCG@10 (+0.0077 đến +0.0135). Sau Holm trên 6 epoch, cả hai kiểm định
   đều < 0.05 ở epoch 1, 2 và 5; epoch 3 và 4 chỉ đạt ở Wilcoxon; epoch 6 không đạt. Mới có một seed.
3. **Chênh lệch 5090 so với H100 ở cùng công thức là +0.005 đến +0.007 NDCG@10**, cùng cỡ với CAP − Text (+0.0105). Không trộn
   kết quả hai máy trong một phép so sánh. Nguyên nhân chưa được tách riêng (khác GPU, bản CUDA của torch, batch chấm điểm).
4. **VIP5 theo paper đạt R@10 0.6602, NDCG@10 0.4350** (bản direct-only cũ: 0.2848 / 0.1306). Nó ngang 0.6B epoch 5 về NDCG@10,
   cao hơn về R@10, và thấp hơn 4B.
5. **LRURec vẫn cao hơn 4B Text epoch 4 trên Beauty** (NDCG@10 0.5303 so với 0.4999). Trên Sports, MGCN và LRURec cao hơn các run 0.6B
   một epoch của H100; ở đó CAP thấp hơn Text.

## Giới hạn khi đọc các số này

- **Các epoch là huấn luyện nối tiếp, không phải huấn luyện N epoch từ đầu.** Mỗi lần nối dùng AdamW mới và LR về 5e-4 rồi cosine:
  0.6B restart ở đầu epoch 2 và 4, 4B restart ở đầu mỗi epoch. Việc 0.6B giảm ở epoch 4 trên test trùng với một lần restart.
- **Chỉ có seed 42.** Chưa có trung bình và độ lệch chuẩn.
- **VIP5 đọc id sản phẩm dạng chữ số, và id của ta theo thứ tự ASIN.** Chỉ xếp ứng viên theo độ gần id với sản phẩm cuối của lịch sử đã cho
  R@10 0.544 trên Beauty và 0.311 trên Sports (ngẫu nhiên: 0.20). Đây không phải rò rỉ nhãn test, nhưng một phần điểm VIP5 có thể
  đến từ thứ tự id. Chưa đo phần này; cách đo là chạy lại VIP5 với id xáo trộn.
- VIP5 không dừng sớm: chạy đủ 10 epoch, tốt nhất ở epoch 9 (val R@10 0.7132), prompt A-3. Val gần như đứng yên ở epoch 10.
  Cổng kiểm tra đạt: val R@10 > 0.20, loss giảm, metric hữu hạn.

## Lỗi cấu hình phải sửa trước khi chạy lại

- `configs/*.yaml` đã commit ghi VD chính là `structured`, nhưng các run VD trên H100 dùng `structured_reduced`. Quy tắc G3 trên Beauty
  cũng chọn `structured_reduced`. Phiên này dùng đúng bản H100 (`configs/r5090/`, suy ra từ `config.yaml` đã lưu của từng run).
- Sports: `g3_sports` ghi VD chính là `structured`, còn run H100 dùng `structured_reduced`. Cần chọn một bản và ghi rõ trong paper.
- Số liệu Sports lệch Bảng 1 của paper: dữ liệu đang dùng có 10,185 người dùng, 6,060 sản phẩm, 97,872 tương tác; Bảng 1 ghi 10,217 / 6,077 / 98,210.
  Lý do: 8 sản phẩm không có ảnh bị loại trước k-core (`data/exclusions/sports_no_image.json`). Vì vậy test
  `test_g1_sports_matches_table1` FAIL khi có dữ liệu Sports (97 test khác đạt; 8 test VIP5 đạt trong venv riêng). Test được giữ nguyên;
  cần cập nhật Bảng 1 hoặc chốt lại cách xử lý 8 sản phẩm này.

## Thời gian và chi phí

Phiên dài khoảng 8.4 giờ tới lúc viết báo cáo, khoảng 4.52 USD (0.540 USD/giờ). Các job GPU chiếm 7.7 giờ.

| Việc (Beauty) | Train 1 epoch | Chấm test 1 lần | Ước tính run từ đầu |
|---|---|---|---|
| 0.6B Text | 274 s | 168 s | 5 epoch: ~27 phút, ~0.24 USD |
| 0.6B CAP | 348 s | 242 s | 5 epoch: ~34 phút, ~0.31 USD |
| 0.6B VD | 447 s | 341 s | 5 epoch: ~44 phút, ~0.40 USD |
| 4B Text | 1512 s | 643 s | 2 epoch: ~63 phút, ~0.57 USD |
| VIP5 paper | – | – | đã đo: 39 phút, ~0.35 USD |
| 7 baseline Sports + fit LRURec | – | – | đã đo: dưới 8 phút |

Ước tính gồm train, một lần chấm test và khoảng 1.5 phút nạp mô hình; mỗi lần chấm val thêm khoảng một lần chấm test.

## Không chạy

- Seed 43, 44 cho 0.6B: giữ lại tới khi chốt số epoch.
- B4 (Sports 4B Text/CAP, Beauty 4B VD, R3-x2): chưa được duyệt. Ước tính cũ ~8.5 giờ, ~4.5 USD, tính cho 1 epoch.

## Cần quyết định cho kế hoạch chạy lại

1. Số epoch cho từng cỡ mô hình. Đề xuất: 0.6B tối đa 5, 4B 2, chọn epoch theo val NDCG@10, một lịch cosine liền mạch.
2. Chạy lại mọi mô hình trong cùng một bảng trên một loại GPU, với 3 seed ít nhất ở 0.6B.
3. VD chính cho Sports: `structured` hay `structured_reduced`.
4. Có chạy VIP5 với id xáo trộn để đo ảnh hưởng của thứ tự id hay không.
