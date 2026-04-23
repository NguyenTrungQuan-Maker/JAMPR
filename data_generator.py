# ============================================================
# data_generator.py — Sinh dữ liệu bài toán CVRP-TW
#
# Mỗi bài toán gồm:
#   - 1 kho hàng (depot) tại vị trí ngẫu nhiên
#   - N khách hàng với tọa độ, nhu cầu, cửa sổ thời gian
#
# Dựa theo phân phối của Solomon R201 (như bài báo mô tả)
# ============================================================

import torch
import numpy as np
from config import Config

# Đặt seed để kết quả có thể tái hiện
np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)


def sinh_mot_bai_toan(n_khach=None):
    """
    Sinh một bài toán CVRP-TW ngẫu nhiên.

    Trả về dict gồm:
        toa_do   : Tensor [N+1, 2]  — tọa độ (x,y), chỉ số 0 là kho
        nhu_cau  : Tensor [N+1]     — nhu cầu (kho = 0)
        cua_so_som: Tensor [N+1]    — thời điểm sớm nhất a_i
        cua_so_muon: Tensor [N+1]   — thời điểm trễ nhất b_i
    """
    if n_khach is None:
        n_khach = Config.SO_KHACH_HANG

    N     = n_khach
    a0    = Config.THOI_GIAN_BAT_DAU
    b0    = Config.THOI_GIAN_KET_THUC
    hi    = Config.THOI_GIAN_PHUC_VU

    # --- Tọa độ ngẫu nhiên trong [0, 100] ---
    toa_do = np.random.uniform(0, 100, size=(N + 1, 2)).astype(np.float32)

    # --- Nhu cầu: lấy mẫu từ phân phối chuẩn, clamp vào [1, 20] ---
    nhu_cau_raw = np.random.normal(loc=8.0, scale=4.0, size=N + 1)
    nhu_cau     = np.clip(np.abs(nhu_cau_raw).astype(int), 1, 20).astype(np.float32)
    nhu_cau[0]  = 0.0  # kho không có nhu cầu

    # --- Cửa sổ thời gian ---
    # Tính khoảng cách L2 từ kho đến từng khách
    khoang_cach_kho = np.linalg.norm(toa_do[1:] - toa_do[0], axis=1)

    cua_so_som  = np.zeros(N + 1, dtype=np.float32)
    cua_so_muon = np.zeros(N + 1, dtype=np.float32)

    # Kho: [0, 100]
    cua_so_som[0]  = a0
    cua_so_muon[0] = b0

    for i in range(1, N + 1):
        d = khoang_cach_kho[i - 1]
        # Biên mẫu: không thể đến trước khoảng cách từ kho
        bien_som  = d + 1
        bien_muon = b0 - d - hi

        if bien_som >= bien_muon:
            # Trường hợp đặc biệt: cửa sổ rất hẹp
            bien_som  = 0
            bien_muon = b0

        # Thời điểm sớm a_i ~ Uniform(bien_som, bien_muon * 0.6)
        a_i = np.random.uniform(bien_som, max(bien_som + 1, bien_muon * 0.6))

        # Độ rộng cửa sổ ~ [10, 30] đơn vị thời gian
        do_rong = np.random.uniform(10, 30)
        b_i     = min(a_i + do_rong, bien_muon)

        cua_so_som[i]  = float(a_i)
        cua_so_muon[i] = float(b_i)

    return {
        "toa_do"     : torch.tensor(toa_do),
        "nhu_cau"    : torch.tensor(nhu_cau),
        "cua_so_som" : torch.tensor(cua_so_som),
        "cua_so_muon": torch.tensor(cua_so_muon),
    }


def sinh_bo_du_lieu(so_instance, n_khach=None):
    """
    Sinh nhiều bài toán và gộp thành batch tensor.

    Trả về dict:
        toa_do    : [B, N+1, 2]
        nhu_cau   : [B, N+1]
        cua_so_som: [B, N+1]
        cua_so_muon:[B, N+1]
    """
    danh_sach = [sinh_mot_bai_toan(n_khach) for _ in range(so_instance)]

    return {
        "toa_do"     : torch.stack([d["toa_do"]      for d in danh_sach]),
        "nhu_cau"    : torch.stack([d["nhu_cau"]     for d in danh_sach]),
        "cua_so_som" : torch.stack([d["cua_so_som"]  for d in danh_sach]),
        "cua_so_muon": torch.stack([d["cua_so_muon"] for d in danh_sach]),
    }


def tinh_khoang_cach(toa_do):
    """
    Tính ma trận khoảng cách Euclidean.

    Args:
        toa_do: Tensor [B, N+1, 2]
    Returns:
        Tensor [B, N+1, N+1]
    """
    # Dùng broadcasting để tính L2
    diff = toa_do.unsqueeze(2) - toa_do.unsqueeze(1)   # [B, N+1, N+1, 2]
    return torch.sqrt((diff ** 2).sum(-1) + 1e-9)


# ============================================================
# Kiểm tra nhanh khi chạy trực tiếp file này
# ============================================================
if __name__ == "__main__":
    print("=== Kiểm tra Data Generator ===\n")

    # Sinh 1 bài toán
    bai_toan = sinh_mot_bai_toan(n_khach=5)
    print("Một bài toán mẫu (5 khách hàng):")
    print(f"  Tọa độ   : {bai_toan['toa_do'].shape}  → {bai_toan['toa_do']}")
    print(f"  Nhu cầu  : {bai_toan['nhu_cau']}")
    print(f"  Cửa sổ [a]: {bai_toan['cua_so_som']}")
    print(f"  Cửa sổ [b]: {bai_toan['cua_so_muon']}")

    # Sinh batch
    bo_du_lieu = sinh_bo_du_lieu(so_instance=4, n_khach=5)
    print(f"\nBatch 4 bài toán:")
    for ten, tensor in bo_du_lieu.items():
        print(f"  {ten:12s}: shape {tensor.shape}")

    print("\n✓ Data Generator hoạt động bình thường!")