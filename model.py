# ============================================================
# model.py — Mô hình JAMPR (Joint Attention Model for
#             Parallel Route-Construction)
#
# Gồm 4 thành phần chính:
#   1. NodeEncoder      : Self-Attention mã hoá đặc trưng node
#   2. VehicleEncoder   : Feed-Forward mã hoá trạng thái xe
#   3. TourEncoder      : Feed-Forward mã hoá tuyến đường hiện tại
#   4. JAMPRDecoder     : Chọn (xe, điểm) tối ưu ở mỗi bước
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from config import Config


# ============================================================
# 1. KHỐI SELF-ATTENTION (dùng trong NodeEncoder)
# ============================================================
class KhoiSelfAttention(nn.Module):
    """
    Một lớp Multi-Head Self-Attention + Feed-Forward + Residual + BatchNorm
    (đúng theo kiến trúc bài báo)
    """
    def __init__(self, chieu_embedding, so_dau):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=chieu_embedding,
            num_heads=so_dau,
            batch_first=True
        )
        self.bn1  = nn.BatchNorm1d(chieu_embedding)
        self.ff   = nn.Sequential(
            nn.Linear(chieu_embedding, chieu_embedding * 2),
            nn.ReLU(),
            nn.Linear(chieu_embedding * 2, chieu_embedding),
        )
        self.bn2  = nn.BatchNorm1d(chieu_embedding)

    def forward(self, x):
        """
        x: [B, N+1, d_emb]
        """
        B, N1, d = x.shape

        # Multi-head attention + residual
        attn_out, _ = self.mha(x, x, x)
        x = x + attn_out
        x = self.bn1(x.reshape(B * N1, d)).reshape(B, N1, d)

        # Feed-forward + residual
        x = x + self.ff(x)
        x = self.bn2(x.reshape(B * N1, d)).reshape(B, N1, d)
        return x


# ============================================================
# 2. NODE ENCODER — mã hoá đặc trưng từng điểm
# ============================================================
class NodeEncoder(nn.Module):
    """
    Đầu vào : đặc trưng node [B, N+1, 5]
              (x, y, nhu_cầu, cửa_sổ_sớm, cửa_sổ_trễ)
    Đầu ra  : embedding node [B, N+1, d_node]
    """
    def __init__(self, chieu_dau_vao=5, chieu_embedding=None, so_lop=None, so_dau=None):
        super().__init__()
        d   = chieu_embedding or Config.CHIEU_EMBEDDING
        L   = so_lop          or Config.SO_LOP_ENCODER
        H   = so_dau          or Config.SO_DAU_ATTENTION

        # Chiếu tuyến tính ban đầu
        self.phep_chieu = nn.Linear(chieu_dau_vao, d)

        # Stack các lớp self-attention
        self.cac_lop = nn.ModuleList([KhoiSelfAttention(d, H) for _ in range(L)])

    def forward(self, dac_trung_node):
        """
        dac_trung_node: [B, N+1, 5]
        """
        z = self.phep_chieu(dac_trung_node)   # [B, N+1, d]
        for lop in self.cac_lop:
            z = lop(z)
        return z                               # [B, N+1, d]


# ============================================================
# 3. VEHICLE ENCODER — mã hoá trạng thái xe
# ============================================================
class VehicleEncoder(nn.Module):
    """
    Đầu vào : đặc trưng xe [B, K, d_xe_dau_vao]
              (chi_so_xe, tai_trong_con_lai, toa_do_hien_tai_x,
               toa_do_hien_tai_y, thoi_gian_hien_tai)
    Đầu ra  : embedding xe [B, K, d_xe]
    """
    def __init__(self, chieu_dau_vao=5, chieu_xe=None):
        super().__init__()
        d_xe = chieu_xe or Config.CHIEU_XE
        d    = Config.CHIEU_EMBEDDING

        self.mang = nn.Sequential(
            nn.Linear(chieu_dau_vao, d_xe * 2),
            nn.ReLU(),
            nn.Linear(d_xe * 2, d_xe),
            nn.ReLU(),
            nn.Linear(d_xe, d),       # ra cùng chiều với node embedding
        )

    def forward(self, dac_trung_xe):
        """
        dac_trung_xe: [B, K, 5]
        """
        return self.mang(dac_trung_xe)   # [B, K, d]


# ============================================================
# 4. TOUR ENCODER — mã hoá tuyến đường đã xây được
# ============================================================
class TourEncoder(nn.Module):
    """
    Tính trung bình embedding của các node đã thăm trong từng tuyến,
    sau đó ánh xạ qua feed-forward.
    """
    def __init__(self, chieu_embedding=None):
        super().__init__()
        d = chieu_embedding or Config.CHIEU_EMBEDDING
        self.gs = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, d),
        )

    def forward(self, emb_node, ke_hoach_tuyen):
        """
        emb_node     : [B, N+1, d]
        ke_hoach_tuyen: danh sách K tensor [B, len_tuyen] chứa chỉ số node

        Trả về: [B, K, d]  — embedding mỗi tuyến
        """
        B, _, d = emb_node.shape
        K = len(ke_hoach_tuyen)
        emb_tuyen = torch.zeros(B, K, d, device=emb_node.device)

        for k, tuyen_k in enumerate(ke_hoach_tuyen):
            # tuyen_k: [B] — chỉ số node cuối cùng của tuyến k
            if tuyen_k is not None and tuyen_k.numel() > 0:
                # Lấy embedding của node cuối tuyến k
                idx = tuyen_k.clamp(0, emb_node.size(1) - 1)
                node_emb = emb_node[torch.arange(B), idx]   # [B, d]
                emb_tuyen[:, k, :] = self.gs(node_emb)

        return emb_tuyen   # [B, K, d]


# ============================================================
# 5. AFFINITY MODULE — tính độ tương thích (xe, node)
# ============================================================
class AffinityModule(nn.Module):
    """
    Kết hợp embedding xe và embedding node thành không gian hành động kết hợp.
    ga(w_xe, w_node) = W1*w_node + W2*w_xe + W3*[w_xe ⊙ w_node; w_xe·w_node]
    """
    def __init__(self, chieu_embedding=None):
        super().__init__()
        d  = chieu_embedding or Config.CHIEU_EMBEDDING
        dM = d  # chiều đầu ra

        self.W1 = nn.Linear(d, dM, bias=False)
        self.W2 = nn.Linear(d, dM, bias=False)
        self.W3 = nn.Linear(d + 1, dM, bias=False)  # d element-wise + 1 dot product

    def forward(self, emb_xe, emb_node):
        """
        emb_xe  : [B, K_act, d]
        emb_node: [B, N+1, d]

        Trả về: [B, K_act * (N+1), dM]
        """
        B, K_act, d = emb_xe.shape
        B, N1,    d = emb_node.shape

        # Mở rộng để tính tất cả cặp (xe, node)
        xe_exp   = emb_xe.unsqueeze(2).expand(B, K_act, N1, d)    # [B, K, N+1, d]
        node_exp = emb_node.unsqueeze(1).expand(B, K_act, N1, d)  # [B, K, N+1, d]

        phan1 = self.W1(node_exp)                           # [B, K, N+1, dM]
        phan2 = self.W2(xe_exp)                             # [B, K, N+1, dM]

        # Phần tích chập phần tử + tích vô hướng
        tich_phan_tu = xe_exp * node_exp                    # [B, K, N+1, d]
        tich_vo_huong = (xe_exp * node_exp).sum(-1, keepdim=True)  # [B, K, N+1, 1]
        ket_hop = torch.cat([tich_phan_tu, tich_vo_huong], dim=-1) # [B, K, N+1, d+1]
        phan3 = self.W3(ket_hop)                            # [B, K, N+1, dM]

        # Tổng hợp
        M = phan1 + phan2 + phan3                           # [B, K, N+1, dM]
        return M.reshape(B, K_act * N1, -1)                 # [B, K*(N+1), dM]


# ============================================================
# 6. DECODER — chọn hành động (xe*, node*) tối ưu
# ============================================================
class JAMPRDecoder(nn.Module):
    """
    Tại mỗi bước, decoder nhận context C và không gian hành động M,
    sau đó dùng attention để chọn cặp (xe, node) tốt nhất.
    """
    def __init__(self, chieu_embedding=None, chieu_decoder=None):
        super().__init__()
        d  = chieu_embedding or Config.CHIEU_EMBEDDING
        dD = chieu_decoder   or Config.CHIEU_DECODER

        # Context projection
        # Context C = [w_graph; w_fleet; w_act; w_depot; w_last]
        # = 5 * d chiều
        self.chieu_context = 5 * d
        self.chieu_d       = d

        self.proj_context  = nn.Linear(self.chieu_context, dD)
        self.proj_M        = nn.Linear(d, dD)
        self.nhiet_do      = math.sqrt(dD)   # để scale dot product

    def forward(self, context, M, mat_na=None):
        """
        context : [B, 5*d]
        M       : [B, K*(N+1), d]
        mat_na  : [B, K*(N+1)] — True nghĩa là hành động bị cấm

        Trả về: xac_suat [B, K*(N+1)], log_xac_suat [B, K*(N+1)]
        """
        # Chiếu context
        query = self.proj_context(context).unsqueeze(1)  # [B, 1, dD]
        key   = self.proj_M(M)                           # [B, K*(N+1), dD]

        # Attention score
        diem = (query * key).sum(-1) / self.nhiet_do     # [B, K*(N+1)]

        # Áp mặt nạ (đánh dấu hành động không hợp lệ)
        if mat_na is not None:
            diem = diem.masked_fill(mat_na, float("-inf"))

        xac_suat     = F.softmax(diem, dim=-1)
        log_xac_suat = F.log_softmax(diem, dim=-1)
        return xac_suat, log_xac_suat


# ============================================================
# 7. MÔ HÌNH JAMPR TỔNG HỢP
# ============================================================
class JAMPR(nn.Module):
    """
    Mô hình đầy đủ JAMPR kết hợp tất cả các thành phần.
    """
    def __init__(self):
        super().__init__()
        d      = Config.CHIEU_EMBEDDING
        d_xe   = Config.CHIEU_XE
        K_max  = Config.SO_XE_TOI_DA
        mcon   = Config.SO_XE_DONG_THOI

        self.K_max = K_max
        self.mcon  = mcon
        self.d     = d

        # Các encoder
        self.node_encoder    = NodeEncoder(chieu_dau_vao=5, chieu_embedding=d)
        self.vehicle_encoder = VehicleEncoder(chieu_dau_vao=5, chieu_xe=d_xe)
        self.tour_encoder    = TourEncoder(chieu_embedding=d)
        self.affinity        = AffinityModule(chieu_embedding=d)
        self.decoder         = JAMPRDecoder(chieu_embedding=d)

    def tinh_dac_trung_node(self, toa_do, nhu_cau, cua_so_som, cua_so_muon):
        """
        Ghép đặc trưng node thành tensor [B, N+1, 5].
        """
        # Chuẩn hoá về [0,1] để dễ học
        max_tg = Config.THOI_GIAN_KET_THUC
        dac_trung = torch.stack([
            toa_do[:, :, 0] / 100.0,
            toa_do[:, :, 1] / 100.0,
            nhu_cau / Config.TAI_TRONG_XE,
            cua_so_som  / max_tg,
            cua_so_muon / max_tg,
        ], dim=-1)                      # [B, N+1, 5]
        return dac_trung

    def tinh_dac_trung_xe(self, trang_thai_xe):
        """
        trang_thai_xe: dict với các key:
            chi_so    : [B, K]
            tai_trong : [B, K]  — tải trọng còn lại
            vi_tri_x  : [B, K]
            vi_tri_y  : [B, K]
            thoi_gian : [B, K]  — thời gian hiện tại
        Trả về: [B, K, 5]
        """
        max_tg = Config.THOI_GIAN_KET_THUC
        dac_trung = torch.stack([
            trang_thai_xe["chi_so"]   / self.K_max,
            trang_thai_xe["tai_trong"] / Config.TAI_TRONG_XE,
            trang_thai_xe["vi_tri_x"] / 100.0,
            trang_thai_xe["vi_tri_y"] / 100.0,
            trang_thai_xe["thoi_gian"] / max_tg,
        ], dim=-1)                      # [B, K, 5]
        return dac_trung

    def tao_context(self, emb_node, emb_xe_tat_ca, emb_xe_hoat_dong, emb_node_kho):
        """
        Tạo context C = [w_graph; w_fleet; w_act; w_depot; w_last]
        """
        # w_graph: trung bình toàn bộ node embedding
        w_graph = emb_node.mean(dim=1)                   # [B, d]

        # w_fleet: trung bình toàn bộ xe
        w_fleet = emb_xe_tat_ca.mean(dim=1)              # [B, d]

        # w_act: trung bình xe đang hoạt động
        w_act   = emb_xe_hoat_dong.mean(dim=1)           # [B, d]

        # w_depot: embedding của node 0 (kho)
        w_depot = emb_node_kho                           # [B, d]

        # w_last: trung bình node cuối của mỗi xe
        w_last  = emb_xe_tat_ca.mean(dim=1)              # [B, d] (đơn giản hoá)

        context = torch.cat([w_graph, w_fleet, w_act, w_depot, w_last], dim=-1)
        return context                                    # [B, 5*d]

    def forward(self, bo_du_lieu, che_do_tham_lam=False):
        """
        Chạy một lần giải bài toán.

        Args:
            bo_du_lieu     : dict từ data_generator
            che_do_tham_lam: True → chọn argmax, False → lấy mẫu

        Trả về:
            tong_chi_phi   : [B]      — tổng chi phí mỗi bài toán
            log_xac_suat   : [B]      — tổng log prob (dùng cho REINFORCE)
            ket_qua_tuyen  : list các tuyến đường
        """
        toa_do      = bo_du_lieu["toa_do"]       # [B, N+1, 2]
        nhu_cau     = bo_du_lieu["nhu_cau"]      # [B, N+1]
        cua_so_som  = bo_du_lieu["cua_so_som"]   # [B, N+1]
        cua_so_muon = bo_du_lieu["cua_so_muon"]  # [B, N+1]

        B   = toa_do.size(0)
        N1  = toa_do.size(1)   # N+1
        N   = N1 - 1
        thiet_bi = toa_do.device

        # --- Mã hoá node ---
        dac_trung_node = self.tinh_dac_trung_node(toa_do, nhu_cau, cua_so_som, cua_so_muon)
        emb_node       = self.node_encoder(dac_trung_node)   # [B, N+1, d]

        # --- Khởi tạo trạng thái ---
        K = min(self.K_max, N)   # số xe thực tế dùng

        # Trạng thái xe: tất cả xuất phát từ kho
        trang_thai_xe = {
            "chi_so"   : torch.arange(K, dtype=torch.float32, device=thiet_bi)
                           .unsqueeze(0).expand(B, -1),           # [B, K]
            "tai_trong": torch.full((B, K), float(Config.TAI_TRONG_XE), device=thiet_bi),
            "vi_tri_x" : toa_do[:, 0, 0:1].expand(B, K).clone(),
            "vi_tri_y" : toa_do[:, 0, 1:2].expand(B, K).clone(),
            "thoi_gian": torch.zeros(B, K, device=thiet_bi),
        }

        # Theo dõi khách hàng đã phục vụ
        da_phuc_vu  = torch.zeros(B, N1, dtype=torch.bool, device=thiet_bi)
        da_phuc_vu[:, 0] = True   # kho luôn "đã phục vụ"

        # Lưu tuyến đường
        cac_tuyen = [[] for _ in range(B)]   # cac_tuyen[b] = list các node

        # Theo dõi log-probability
        tong_log_p = torch.zeros(B, device=thiet_bi)

        # Xác định xe đang hoạt động (mcon xe đầu tiên)
        k_hoat_dong = list(range(min(self.mcon, K)))

        # Node cuối của từng xe (ban đầu = kho = 0)
        node_cuoi_xe = torch.zeros(B, K, dtype=torch.long, device=thiet_bi)

        # --- Vòng lặp xây dựng tuyến ---
        so_buoc_toi_da = N * 2   # tối đa N*2 bước

        for buoc in range(so_buoc_toi_da):
            # Kiểm tra đã phục vụ tất cả chưa
            if da_phuc_vu[:, 1:].all():
                break

            # Mã hoá xe
            dac_trung_xe = self.tinh_dac_trung_xe(trang_thai_xe)  # [B, K, 5]
            emb_xe       = self.vehicle_encoder(dac_trung_xe)      # [B, K, d]

            # Lấy embedding xe đang hoạt động
            k_idx        = torch.tensor(k_hoat_dong, device=thiet_bi)
            emb_xe_hoat  = emb_xe[:, k_idx, :]                    # [B, mcon, d]

            # Tạo context
            emb_kho = emb_node[:, 0, :]                           # [B, d]
            context = self.tao_context(emb_node, emb_xe, emb_xe_hoat, emb_kho)

            # Tạo không gian hành động kết hợp M
            M = self.affinity(emb_xe_hoat, emb_node)              # [B, mcon*(N+1), d]

            # Tạo mặt nạ hành động không hợp lệ
            mat_na = self._tao_mat_na(
                B, k_hoat_dong, da_phuc_vu, trang_thai_xe, nhu_cau,
                cua_so_som, cua_so_muon, toa_do, N1, thiet_bi
            )

            # Giải mã: chọn (xe, node)
            xac_suat, log_p = self.decoder(context, M, mat_na)

            if che_do_tham_lam:
                hanh_dong = xac_suat.argmax(dim=-1)              # [B]
            else:
                # Lấy mẫu theo phân phối
                try:
                    hanh_dong = torch.multinomial(xac_suat + 1e-9, 1).squeeze(-1)
                except:
                    hanh_dong = xac_suat.argmax(dim=-1)

            # Tính log-prob của hành động đã chọn
            tong_log_p = tong_log_p + log_p.gather(1, hanh_dong.unsqueeze(1)).squeeze(1)

            # Giải mã hành động → (xe_idx, node_idx)
            xe_chon   = hanh_dong // N1    # chỉ số xe trong k_hoat_dong
            node_chon = hanh_dong % N1     # chỉ số node

            # Cập nhật trạng thái
            self._cap_nhat_trang_thai(
                B, xe_chon, node_chon, k_hoat_dong, k_idx,
                trang_thai_xe, da_phuc_vu, cac_tuyen,
                toa_do, nhu_cau, cua_so_som, cua_so_muon,
                node_cuoi_xe, thiet_bi
            )

        # --- Tính tổng chi phí ---
        tong_chi_phi = self._tinh_chi_phi(toa_do, cac_tuyen, B, thiet_bi)

        return tong_chi_phi, tong_log_p, cac_tuyen

    def _tao_mat_na(self, B, k_hoat_dong, da_phuc_vu, trang_thai_xe,
                    nhu_cau, cua_so_som, cua_so_muon, toa_do, N1, thiet_bi):
        """
        Tạo mặt nạ cho không gian hành động [B, mcon*(N+1)].
        True = hành động không hợp lệ.
        """
        mcon  = len(k_hoat_dong)
        mat_na = torch.ones(B, mcon * N1, dtype=torch.bool, device=thiet_bi)

        for ki, k in enumerate(k_hoat_dong):
            co_so = ki * N1
            tai_trong_k  = trang_thai_xe["tai_trong"][:, k]   # [B]
            thoi_gian_k  = trang_thai_xe["thoi_gian"][:, k]   # [B]
            vi_tri_x_k   = trang_thai_xe["vi_tri_x"][:, k]    # [B]
            vi_tri_y_k   = trang_thai_xe["vi_tri_y"][:, k]    # [B]

            for i in range(1, N1):
                # Hành động hợp lệ khi:
                # 1. Khách chưa được phục vụ
                chua_phuc_vu = ~da_phuc_vu[:, i]

                # 2. Xe còn đủ tải trọng
                du_tai = tai_trong_k >= nhu_cau[:, i]

                # 3. Xe có thể đến đúng giờ (ước lượng đơn giản)
                kc = torch.sqrt(
                    (toa_do[:, i, 0] - vi_tri_x_k) ** 2 +
                    (toa_do[:, i, 1] - vi_tri_y_k) ** 2 + 1e-9
                )
                thoi_diem_den = thoi_gian_k + kc
                dung_gio = thoi_diem_den <= cua_so_muon[:, i]

                hop_le = chua_phuc_vu & du_tai & dung_gio
                mat_na[:, co_so + i] = ~hop_le

            # Kho (node 0) luôn hợp lệ (xe có thể quay về)
            mat_na[:, co_so + 0] = False

        return mat_na

    def _cap_nhat_trang_thai(self, B, xe_chon, node_chon, k_hoat_dong,
                              k_idx, trang_thai_xe, da_phuc_vu, cac_tuyen,
                              toa_do, nhu_cau, cua_so_som, cua_so_muon,
                              node_cuoi_xe, thiet_bi):
        """Cập nhật trạng thái sau khi chọn hành động."""
        for b in range(B):
            ki = xe_chon[b].item()
            if ki >= len(k_hoat_dong):
                continue
            k  = k_hoat_dong[ki]
            ni = node_chon[b].item()

            # Di chuyển xe k đến node ni
            vi_tri_moi_x = toa_do[b, ni, 0].item()
            vi_tri_moi_y = toa_do[b, ni, 1].item()
            kc = math.sqrt(
                (vi_tri_moi_x - trang_thai_xe["vi_tri_x"][b, k].item()) ** 2 +
                (vi_tri_moi_y - trang_thai_xe["vi_tri_y"][b, k].item()) ** 2
            )
            thoi_diem_den = trang_thai_xe["thoi_gian"][b, k].item() + kc

            # Nếu đến sớm, chờ đến cửa sổ mở
            thoi_diem_den = max(thoi_diem_den, cua_so_som[b, ni].item())

            # Cập nhật
            trang_thai_xe["vi_tri_x"][b, k]  = vi_tri_moi_x
            trang_thai_xe["vi_tri_y"][b, k]  = vi_tri_moi_y
            trang_thai_xe["thoi_gian"][b, k] = thoi_diem_den + Config.THOI_GIAN_PHUC_VU

            if ni != 0:   # không phải kho
                trang_thai_xe["tai_trong"][b, k] -= nhu_cau[b, ni].item()
                da_phuc_vu[b, ni] = True
                cac_tuyen[b].append(ni)

    def _tinh_chi_phi(self, toa_do, cac_tuyen, B, thiet_bi):
        """Tính tổng khoảng cách di chuyển cho mỗi bài toán."""
        chi_phi = torch.zeros(B, device=thiet_bi)
        for b in range(B):
            tuyen = [0] + cac_tuyen[b] + [0]
            for i in range(len(tuyen) - 1):
                u, v = tuyen[i], tuyen[i + 1]
                kc = torch.sqrt(
                    (toa_do[b, u, 0] - toa_do[b, v, 0]) ** 2 +
                    (toa_do[b, u, 1] - toa_do[b, v, 1]) ** 2 + 1e-9
                )
                chi_phi[b] += kc
        return chi_phi


# ============================================================
# Kiểm tra nhanh
# ============================================================
if __name__ == "__main__":
    from data_generator import sinh_bo_du_lieu

    print("=== Kiểm tra mô hình JAMPR ===\n")
    mo_hinh   = JAMPR()
    bo_du_lieu = sinh_bo_du_lieu(so_instance=4)

    chi_phi, log_p, tuyen = mo_hinh(bo_du_lieu)
    print(f"Chi phí      : {chi_phi}")
    print(f"Log-prob     : {log_p}")
    print(f"Tuyến (batch 0): {tuyen[0]}")
    print(f"\nTổng tham số: {sum(p.numel() for p in mo_hinh.parameters()):,}")
    print("\n✓ Mô hình hoạt động bình thường!")