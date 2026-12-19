# Việc 3: VBPR đủ bias (`vbpr_full`)

Chỉ dùng CPU. Thêm hai số hạng còn thiếu so với phương trình 4 của He và McAuley (2016):

    x_ui = β_i + γ_uᵀγ_i + θ_uᵀ(E f_i) + β'ᵀf_i

α và β_u bị bỏ vì triệt tiêu trong BPR và không đổi thứ hạng trong từng user.

- Code: lớp `VBPRFull` trong `src/llm_rerank/baselines/vbpr.py`; `scripts/run_baseline.py --method vbpr_full`. `vbpr` giữ nguyên hành vi cũ.
- Hai bias khởi tạo bằng 0, nên với cùng seed, hai bản bắt đầu từ cùng điểm số. Cả hai bias dùng chung hệ số L2 0,01 với các tham số khác.
- Mọi thứ khác như bản cũ: seed 42, 128 + 128 chiều, CLIP ViT-B/32, Adam 1e-3, batch 512, tối đa 100 epoch, patience 10, chọn epoch theo
  validation R@10 trên toàn catalogue, cùng 50 ứng viên random49. Không tinh chỉnh gì thêm.
- Chạy lại: hai lệnh ở đầu `scripts/compare_vbpr_full.py`, rồi `python scripts/compare_vbpr_full.py`.

**Đối chứng thiết bị.** Chạy lại VBPR cũ trên CPU cho **đúng 100% thứ hạng** của bản GPU (cùng best epoch 63), nên khác biệt bên dưới không do CPU/GPU.

## Kết quả (test, 3.773 user, không có hòa điểm ở item đúng)

| | best epoch | val R@10 | R@1 | R@5 | R@10 | R@20 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|---|---|---|---|
| VBPR cũ | 63 | 0,1052 | 0,1789 | 0,4445 | 0,6157 | 0,8113 | 0,3704 | 0,4197 |
| **VBPR đủ bias** | 57 | 0,1079 | 0,1770 | 0,4458 | 0,6107 | 0,8057 | 0,3682 | 0,4176 |

VBPR đủ bias trừ các phương pháp khác (p Holm trong 9 so sánh: bootstrap / Wilcoxon):

| So với | ΔNDCG@10 [95% CI] | p Holm | ΔR@10 [95% CI] | p Holm |
|---|---|---|---|---|
| VBPR cũ | −0,0022 [−0,0059; +0,0016] | 0,27 / 0,25 | −0,0050 [−0,0127; +0,0027] | 0,43 / 0,39 |
| MMGCN | +0,0233 [+0,0130; +0,0333] | 0,002 / <0,001 | +0,0053 [−0,0106; +0,0209] | 0,54 / 0,51 |
| MGCN | −0,0283 [−0,0375; −0,0192] | 0,002 / <0,001 | −0,0474 [−0,0620; −0,0331] | 0,002 / <0,001 |
| LRURec | −0,1621 [−0,1750; −0,1499] | 0,002 / <0,001 | −0,1349 [−0,1519; −0,1185] | 0,002 / <0,001 |
| Qwen3-4B Text | −0,0973 [−0,1094; −0,0854] | 0,002 / <0,001 | −0,1051 [−0,1218; −0,0889] | 0,002 / <0,001 |
| Qwen3-4B CAP | −0,0994 [−0,1112; −0,0875] | 0,002 / <0,001 | −0,1045 [−0,1209; −0,0886] | 0,002 / <0,001 |

(Bootstrap: 0,002 là giá trị nhỏ nhất có thể sau Holm với 9 so sánh. Random, Popularity, VIP5 đều kém VBPR rất xa.)

**Kết luận.** Thêm bias không làm VBPR tốt hơn trên protocol này: val tăng nhẹ, test không khác có ý nghĩa. Thứ hạng các phương pháp giữ nguyên.
Dự đoán trong `results/baseline_audit/reimplementation_vs_papers.md` rằng thiếu bias làm VBPR **bị đánh giá thấp** không được xác nhận.
Giới hạn: 1 seed, siêu tham số không tinh chỉnh.

Bảng 5 mới: `tables/baselines_beauty_random49_full.tex` (có cả hai dòng VBPR). Nên dùng dòng "đủ bias" trong paper vì khớp bài gốc.

## English text for the paper

> **VBPR.** We use the full predictor of He and McAuley (2016), including the item bias and the visual bias, with CLIP ViT-B/32 image
> features. The model is trained with BPR on the training items, and the epoch is selected by validation Recall@10. It reaches Recall@10 0.611
> and NDCG@10 0.368. Removing the two bias terms gives nearly the same result (0.616 and 0.370; paired differences not significant, p ≥ 0.20), so
> the comparison with the other methods does not depend on this choice.
