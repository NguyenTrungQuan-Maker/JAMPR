# ============================================================
# trainer.py — Huấn luyện JAMPR bằng thuật toán REINFORCE
#
# Thuật toán:
#   1. Với mỗi batch bài toán, chạy mô hình → chi phí + log-prob
#   2. Tính baseline bằng cách chạy tham lam (greedy rollout)
#   3. Cập nhật gradient: ∇θ = E[(R - b) * ∇log π]
# ============================================================

import torch
import torch.optim as optim
import copy
import time
from config import Config
from data_generator import sinh_bo_du_lieu
from model import JAMPR


def huan_luyen():
    """
    Hàm huấn luyện chính.
    """
    print("=" * 55)
    print("   HUẤN LUYỆN MÔ HÌNH JAMPR (Phiên bản nhỏ - Demo)")
    print("=" * 55)
    print(f"  Số khách hàng   : {Config.SO_KHACH_HANG}")
    print(f"  Số instance/epoch: {Config.SO_INSTANCE_TRAIN}")
    print(f"  Số epoch        : {Config.SO_EPOCH}")
    print(f"  Batch size      : {Config.BATCH_SIZE}")
    print(f"  Thiết bị        : {Config.THIET_BI}")
    print("=" * 55)

    thiet_bi = torch.device(Config.THIET_BI)

    # --- Khởi tạo mô hình ---
    mo_hinh   = JAMPR().to(thiet_bi)
    toi_uu    = optim.Adam(mo_hinh.parameters(), lr=Config.TOC_DO_HOC)
    lich_lr   = optim.lr_scheduler.LambdaLR(
        toi_uu,
        lr_lambda=lambda epoch: 1 / (1 + Config.HE_SO_GIAM_LR * epoch)
    )

    # --- Baseline model (bản sao tham lam) ---
    mo_hinh_baseline = copy.deepcopy(mo_hinh).to(thiet_bi)
    mo_hinh_baseline.eval()

    # --- Sinh dữ liệu validation cố định ---
    print("\nĐang sinh dữ liệu validation...")
    du_lieu_val = sinh_bo_du_lieu(Config.SO_INSTANCE_VAL)
    du_lieu_val = {k: v.to(thiet_bi) for k, v in du_lieu_val.items()}

    lich_su_mat_mat = []
    lich_su_chi_phi = []
    chi_phi_tot_nhat = float("inf")

    print("\nBắt đầu huấn luyện...\n")

    for epoch in range(1, Config.SO_EPOCH + 1):
        thoi_gian_bat_dau = time.time()
        mo_hinh.train()

        tong_mat_mat  = 0.0
        so_batch      = Config.SO_INSTANCE_TRAIN // Config.BATCH_SIZE

        for batch_idx in range(so_batch):
            # Sinh dữ liệu huấn luyện mới cho mỗi batch
            du_lieu = sinh_bo_du_lieu(Config.BATCH_SIZE)
            du_lieu = {k: v.to(thiet_bi) for k, v in du_lieu.items()}

            # --- Chạy mô hình (stochastic) ---
            chi_phi, log_p, _ = mo_hinh(du_lieu, che_do_tham_lam=False)

            # --- Chạy baseline (greedy, không tính gradient) ---
            with torch.no_grad():
                chi_phi_baseline, _, _ = mo_hinh_baseline(du_lieu, che_do_tham_lam=True)

            # --- Tính REINFORCE loss ---
            # L = E[(R - b) * (-log π)]
            # R = chi phí (muốn giảm), b = baseline
            loi_the  = (chi_phi - chi_phi_baseline).detach()
            mat_mat  = (loi_the * (-log_p)).mean()

            # --- Cập nhật gradient ---
            toi_uu.zero_grad()
            mat_mat.backward()
            torch.nn.utils.clip_grad_norm_(mo_hinh.parameters(), Config.CLIP_GRADIENT)
            toi_uu.step()

            tong_mat_mat += mat_mat.item()

        # --- Cập nhật learning rate ---
        lich_lr.step()

        # --- Đánh giá trên validation set ---
        mo_hinh.eval()
        with torch.no_grad():
            chi_phi_val, _, _ = mo_hinh(du_lieu_val, che_do_tham_lam=True)
        chi_phi_tb_val = chi_phi_val.mean().item()

        mat_mat_tb = tong_mat_mat / max(so_batch, 1)
        thoi_gian  = time.time() - thoi_gian_bat_dau

        lich_su_mat_mat.append(mat_mat_tb)
        lich_su_chi_phi.append(chi_phi_tb_val)

        print(f"Epoch {epoch:3d}/{Config.SO_EPOCH} | "
              f"Mất mát: {mat_mat_tb:8.2f} | "
              f"Chi phí val: {chi_phi_tb_val:8.2f} | "
              f"Thời gian: {thoi_gian:.1f}s")

        # --- Lưu mô hình tốt nhất ---
        if chi_phi_tb_val < chi_phi_tot_nhat:
            chi_phi_tot_nhat = chi_phi_tb_val
            torch.save(mo_hinh.state_dict(), Config.LUU_MODEL)
            print(f"         → Đã lưu mô hình tốt nhất (chi phí: {chi_phi_tot_nhat:.2f})")

        # --- Cập nhật baseline mỗi 5 epoch ---
        if epoch % 5 == 0:
            mo_hinh_baseline = copy.deepcopy(mo_hinh)
            mo_hinh_baseline.eval()
            print(f"         → Đã cập nhật baseline model")

    print("\n" + "=" * 55)
    print(f"Huấn luyện hoàn tất!")
    print(f"Chi phí validation tốt nhất: {chi_phi_tot_nhat:.2f}")
    print(f"Model đã lưu tại: {Config.LUU_MODEL}")
    print("=" * 55)

    return mo_hinh, lich_su_mat_mat, lich_su_chi_phi


def danh_gia(mo_hinh=None, so_instance=None):
    """
    Đánh giá mô hình trên test set.
    """
    thiet_bi = torch.device(Config.THIET_BI)

    if mo_hinh is None:
        mo_hinh = JAMPR().to(thiet_bi)
        mo_hinh.load_state_dict(torch.load(Config.LUU_MODEL, map_location=thiet_bi))
        print(f"Đã tải mô hình từ: {Config.LUU_MODEL}")

    if so_instance is None:
        so_instance = Config.SO_INSTANCE_TEST

    mo_hinh.eval()
    du_lieu_test = sinh_bo_du_lieu(so_instance)
    du_lieu_test = {k: v.to(thiet_bi) for k, v in du_lieu_test.items()}

    print(f"\nĐánh giá trên {so_instance} bài toán test...")

    with torch.no_grad():
        # Greedy decoding
        thoi_gian_bd = time.time()
        chi_phi_greedy, _, tuyen_greedy = mo_hinh(du_lieu_test, che_do_tham_lam=True)
        thoi_gian_greedy = time.time() - thoi_gian_bd

        # Sampling (1280 mẫu → chọn tốt nhất)
        chi_phi_tot_nhat = chi_phi_greedy.clone()
        thoi_gian_bd = time.time()
        for _ in range(10):   # rút gọn từ 1280 → 10 để chạy nhanh
            cp, _, _ = mo_hinh(du_lieu_test, che_do_tham_lam=False)
            chi_phi_tot_nhat = torch.minimum(chi_phi_tot_nhat, cp)
        thoi_gian_sampling = time.time() - thoi_gian_bd

    print("\n" + "=" * 45)
    print("       KẾT QUẢ ĐÁNH GIÁ")
    print("=" * 45)
    print(f"  Greedy  - Chi phí TB : {chi_phi_greedy.mean():.2f} "
          f"± {chi_phi_greedy.std():.2f}  ({thoi_gian_greedy:.2f}s)")
    print(f"  Sampling- Chi phí TB : {chi_phi_tot_nhat.mean():.2f} "
          f"± {chi_phi_tot_nhat.std():.2f}  ({thoi_gian_sampling:.2f}s)")
    print("=" * 45)

    return chi_phi_greedy, chi_phi_tot_nhat


# ============================================================
# Chạy trực tiếp file này để test trainer
# ============================================================
if __name__ == "__main__":
    mo_hinh, mat_mat, chi_phi = huan_luyen()
    danh_gia(mo_hinh)