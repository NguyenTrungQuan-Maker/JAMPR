# ============================================================
# config.py — Cấu hình toàn bộ tham số cho mô hình JAMPR
# ============================================================

class Config:
    # --- Dữ liệu ---
    SO_KHACH_HANG      = 10       # Số khách hàng mỗi bài toán (N)
    SO_INSTANCE_TRAIN  = 200      # Số bài toán dùng để huấn luyện
    SO_INSTANCE_VAL    = 50       # Số bài toán dùng để kiểm tra
    SO_INSTANCE_TEST   = 50       # Số bài toán dùng để đánh giá
    TAI_TRONG_XE       = 50       # Sức chứa tối đa của mỗi xe (Q)

    # --- Thời gian ---
    THOI_GIAN_BAT_DAU  = 0        # Thời điểm bắt đầu (a0)
    THOI_GIAN_KET_THUC = 100      # Thời điểm kết thúc (b0)
    THOI_GIAN_PHUC_VU  = 2        # Thời gian phục vụ mỗi khách (hi)

    # --- Mô hình ---
    CHIEU_EMBEDDING    = 64       # Chiều embedding node (dnode)
    CHIEU_XE           = 32       # Chiều embedding xe (dvehicle)
    SO_DAU_ATTENTION   = 4        # Số head trong multi-head attention (H)
    SO_LOP_ENCODER     = 3        # Số lớp self-attention trong node encoder
    CHIEU_DECODER      = 128      # Chiều ẩn trong decoder
    SO_XE_DONG_THOI    = 2        # Số xe xây dựng song song (mcon)
    SO_XE_TOI_DA       = 5        # Số xe tối đa trong đội

    # --- Huấn luyện ---
    SO_EPOCH           = 20       # Số epoch huấn luyện (nhỏ để chạy nhanh)
    BATCH_SIZE         = 32       # Số instance mỗi batch
    TOC_DO_HOC         = 1e-4     # Learning rate ban đầu
    HE_SO_GIAM_LR      = 0.001    # Hệ số giảm learning rate theo epoch
    CLIP_GRADIENT      = 1.0      # Giới hạn norm gradient

    # --- Khác ---
    SEED               = 42       # Seed ngẫu nhiên để tái hiện kết quả
    THIET_BI           = "cpu"    # "cpu" hoặc "cuda" nếu có GPU
    LUU_MODEL          = "model_jampr.pt"  # Tên file lưu model