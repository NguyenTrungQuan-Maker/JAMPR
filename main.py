# ============================================================
# main.py — Điểm vào chính để chạy toàn bộ JAMPR
#
# Cách chạy:
#   python main.py              → huấn luyện + đánh giá + vẽ đồ thị
#   python main.py --chi-danh-gia → chỉ đánh giá model đã lưu
# ============================================================

import argparse
import math
import torch
import matplotlib
matplotlib.use("Agg")   # không cần màn hình để vẽ
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import Config
from data_generator import sinh_bo_du_lieu
from model import JAMPR
from trainer import huan_luyen, danh_gia


# ============================================================
# VẼ ĐỒ THỊ ĐƯỜNG HỌC
# ============================================================
def ve_lich_su_huan_luyen(lich_su_mat_mat, lich_su_chi_phi):
    """Vẽ và lưu biểu đồ quá trình huấn luyện."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Lịch sử huấn luyện JAMPR", fontsize=14, fontweight="bold")

    ax1.plot(lich_su_mat_mat, color="#2196F3", linewidth=2)
    ax1.set_title("Hàm mất mát (REINFORCE Loss)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(lich_su_chi_phi, color="#4CAF50", linewidth=2)
    ax2.set_title("Chi phí validation (Greedy)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Chi phí trung bình")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("lich_su_huan_luyen.png", dpi=120, bbox_inches="tight")
    print("\nĐã lưu biểu đồ: lich_su_huan_luyen.png")


# ============================================================
# VẼ TUYẾN ĐƯỜNG ĐÃ GIẢI — ĐẦY ĐỦ THÔNG TIN
# ============================================================
def ve_tuyen_duong(toa_do, tuyen, chi_phi, nhu_cau, cua_so_som, cua_so_muon, so_bai=None):
    """
    Vẽ tất cả bài toán với thông tin chi tiết.

    Args:
        toa_do      : Tensor [B, N+1, 2]
        tuyen       : list các node theo thứ tự thăm
        chi_phi     : Tensor [B]
        nhu_cau     : Tensor [B, N+1]
        cua_so_som  : Tensor [B, N+1]
        cua_so_muon : Tensor [B, N+1]
        so_bai      : None = vẽ tất cả
    """
    B = toa_do.size(0)
    if so_bai is None:
        so_bai = B
    so_bai = min(so_bai, B)

    # Tính số hàng/cột layout
    so_cot = min(4, so_bai)
    so_hang = math.ceil(so_bai / so_cot)

    fig, axes = plt.subplots(so_hang, so_cot,
                              figsize=(6 * so_cot, 6 * so_hang))
    fig.patch.set_facecolor("#F0F4F8")

    # Đảm bảo axes luôn là mảng 2 chiều
    if so_hang == 1 and so_cot == 1:
        axes = [[axes]]
    elif so_hang == 1:
        axes = [axes]
    elif so_cot == 1:
        axes = [[ax] for ax in axes]

    # Màu cho từng chặng đường
    MAU_TUYEN = ["#E53935", "#1E88E5", "#43A047", "#FB8C00",
                 "#8E24AA", "#00ACC1", "#F4511E", "#7CB342"]

    for b in range(so_bai):
        hang = b // so_cot
        cot  = b % so_cot
        ax   = axes[hang][cot]

        coords  = toa_do[b].numpy()
        nd      = nhu_cau[b].numpy()
        a_som   = cua_so_som[b].numpy()
        a_muon  = cua_so_muon[b].numpy()
        N1      = coords.shape[0]

        # Nền và lưới
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, alpha=0.15, color="#90A4AE", linestyle="--")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CFD8DC")

        # ── Vẽ tuyến đường ──
        thu_tu = [0] + tuyen[b] + [0]
        so_chuyen = 0
        for i in range(len(thu_tu) - 1):
            u = thu_tu[i]
            v = thu_tu[i + 1]
            if u >= N1 or v >= N1:
                continue
            mau = MAU_TUYEN[so_chuyen % len(MAU_TUYEN)]
            # Đường thẳng mờ
            ax.plot([coords[u, 0], coords[v, 0]],
                    [coords[u, 1], coords[v, 1]],
                    color=mau, lw=1.8, alpha=0.6, zorder=2)
            # Mũi tên chỉ hướng
            dx = coords[v, 0] - coords[u, 0]
            dy = coords[v, 1] - coords[u, 1]
            ax.annotate("",
                xy=(coords[u, 0] + dx * 0.65, coords[u, 1] + dy * 0.65),
                xytext=(coords[u, 0] + dx * 0.35, coords[u, 1] + dy * 0.35),
                arrowprops=dict(arrowstyle="-|>", color=mau,
                                lw=1.5, mutation_scale=12),
                zorder=3)
            # Đánh số thứ tự chặng
            mx = (coords[u, 0] + coords[v, 0]) / 2
            my = (coords[u, 1] + coords[v, 1]) / 2
            ax.text(mx, my, str(i + 1), fontsize=6.5, color=mau,
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.7, ec="none"),
                    zorder=4)
            if v == 0:
                so_chuyen += 1

        # ── Vẽ kho hàng ──
        ax.scatter(coords[0, 0], coords[0, 1],
                   s=300, c="#FF5722", marker="*", zorder=6,
                   edgecolors="#B71C1C", linewidth=1.2, label="Kho hàng")
        ax.text(coords[0, 0] + 2, coords[0, 1] + 3,
                "KHO", fontsize=7.5, fontweight="bold",
                color="#B71C1C", zorder=7)

        # ── Vẽ khách hàng (màu theo đã/chưa phục vụ) ──
        da_phuc_vu = set(tuyen[b])
        for i in range(1, N1):
            mau_diem = "#1E88E5" if i in da_phuc_vu else "#EF9A9A"
            ax.scatter(coords[i, 0], coords[i, 1],
                       s=100, c=mau_diem, marker="o", zorder=5,
                       edgecolors="white", linewidth=1.0)

            # Nhãn: số khách + nhu cầu + cửa sổ thời gian
            nhan = (f"{i}\n"
                    f"nc:{nd[i]:.0f}\n"
                    f"[{a_som[i]:.0f},{a_muon[i]:.0f}]")
            ax.text(coords[i, 0] + 1.5, coords[i, 1] + 2,
                    nhan, fontsize=5.5, color="#263238",
                    va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2",
                              fc="white", alpha=0.75, ec="none"))

        # ── Tiêu đề & thống kê ──
        so_kh_phuc_vu = len(da_phuc_vu)
        so_kh_total   = N1 - 1
        ti_le         = so_kh_phuc_vu / so_kh_total * 100

        ax.set_title(
            f"Bài toán {b+1}  |  Chi phí: {chi_phi[b]:.1f}  |  "
            f"Phục vụ: {so_kh_phuc_vu}/{so_kh_total} khách ({ti_le:.0f}%)",
            fontsize=9, fontweight="bold", pad=8,
            color="#1A237E"
        )
        ax.set_xlim(-5, 108)
        ax.set_ylim(-8, 110)
        ax.set_xlabel("Tọa độ X", fontsize=7, color="#546E7A")
        ax.set_ylabel("Tọa độ Y", fontsize=7, color="#546E7A")
        ax.tick_params(labelsize=7)

        # ── Chú thích nhỏ trong ô ──
        ax.text(0.01, 0.01,
                "● Xanh = đã phục vụ  ● Đỏ nhạt = chưa phục vụ\n"
                "nc = nhu cầu  [a,b] = cửa sổ thời gian",
                transform=ax.transAxes, fontsize=5.5,
                color="#546E7A", va="bottom",
                bbox=dict(boxstyle="round", fc="white", alpha=0.8, ec="none"))

    # Ẩn ô trống nếu số bài không chia hết số cột
    for b in range(so_bai, so_hang * so_cot):
        hang = b // so_cot
        cot  = b % so_cot
        axes[hang][cot].set_visible(False)

    # ── Legend chung ──
    from matplotlib.lines import Line2D
    legend_items = [
        mpatches.Patch(color="#FF5722", label="Kho hàng (★)"),
        mpatches.Patch(color="#1E88E5", label="Khách đã phục vụ"),
        mpatches.Patch(color="#EF9A9A", label="Khách chưa phục vụ"),
        Line2D([0], [0], color="#E53935", lw=2, label="Tuyến xe 1"),
        Line2D([0], [0], color="#1E88E5", lw=2, label="Tuyến xe 2"),
        Line2D([0], [0], color="#43A047", lw=2, label="Tuyến xe 3"),
    ]
    fig.legend(handles=legend_items, loc="lower center",
               ncol=6, fontsize=8, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    plt.suptitle(
        f"Kết quả giải CVRP-TW bằng JAMPR  —  {so_bai} bài toán",
        fontsize=14, fontweight="bold", color="#1A237E", y=1.01
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig("ket_qua_tuyen_duong.png", dpi=130, bbox_inches="tight")
    print(f"Đã lưu biểu đồ: ket_qua_tuyen_duong.png ({so_bai} bài toán)")


# ============================================================
# CHƯƠNG TRÌNH CHÍNH
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="JAMPR — CVRP-TW Solver")
    parser.add_argument(
        "--chi-danh-gia",
        action="store_true",
        help="Chỉ đánh giá mô hình đã lưu (bỏ qua huấn luyện)"
    )
    tham_so = parser.parse_args()

    print("\n" + "=" * 55)
    print("   JAMPR — Vehicle Routing with Time Windows")
    print("   (Phiên bản Demo — Dữ liệu nhỏ)")
    print("=" * 55)

    thiet_bi = torch.device(Config.THIET_BI)

    if not tham_so.chi_danh_gia:
        # --- HUẤN LUYỆN ---
        mo_hinh, lich_su_mat_mat, lich_su_chi_phi = huan_luyen()

        # Vẽ biểu đồ huấn luyện
        ve_lich_su_huan_luyen(lich_su_mat_mat, lich_su_chi_phi)

    else:
        # --- CHỈ ĐÁNH GIÁ ---
        print("\nChế độ: Chỉ đánh giá mô hình đã lưu")
        mo_hinh = JAMPR().to(thiet_bi)
        try:
            mo_hinh.load_state_dict(torch.load(Config.LUU_MODEL, map_location=thiet_bi))
            print(f"Đã tải mô hình: {Config.LUU_MODEL}")
        except FileNotFoundError:
            print(f"Không tìm thấy '{Config.LUU_MODEL}'. Hãy huấn luyện trước!")
            return

    # --- ĐÁNH GIÁ ---
    chi_phi_greedy, chi_phi_sampling = danh_gia(mo_hinh)

    # --- VẼ TẤT CẢ TUYẾN ĐƯỜNG ---
    print("\nVẽ tuyến đường cho tất cả bài toán test...")
    so_vi_du = Config.SO_INSTANCE_TEST
    du_lieu_vi_du = sinh_bo_du_lieu(so_vi_du)
    du_lieu_vi_du_gpu = {k: v.to(thiet_bi) for k, v in du_lieu_vi_du.items()}

    mo_hinh.eval()
    with torch.no_grad():
        cp, _, cac_tuyen = mo_hinh(du_lieu_vi_du_gpu, che_do_tham_lam=True)

    ve_tuyen_duong(
        toa_do      = du_lieu_vi_du["toa_do"].cpu(),
        tuyen       = cac_tuyen,
        chi_phi     = cp.cpu(),
        nhu_cau     = du_lieu_vi_du["nhu_cau"].cpu(),
        cua_so_som  = du_lieu_vi_du["cua_so_som"].cpu(),
        cua_so_muon = du_lieu_vi_du["cua_so_muon"].cpu(),
    )

    print("\n✓ Hoàn tất! Các file đầu ra:")
    print("   - model_jampr.pt            (mô hình đã huấn luyện)")
    if not tham_so.chi_danh_gia:
        print("   - lich_su_huan_luyen.png    (biểu đồ quá trình học)")
    print("   - ket_qua_tuyen_duong.png   (tuyến đường mẫu)")


if __name__ == "__main__":
    main()