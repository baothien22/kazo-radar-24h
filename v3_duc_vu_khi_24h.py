import os
import re
import gc
import io
import time
import json
import sqlite3
import urllib.request
import xml.etree.ElementTree as ET
from huggingface_hub import HfApi, hf_hub_download
from v3_loi_da_nang import (
    zstd, lat_tung_du_lieu, bam_sieu_toc_64,
    cham_diem_va_phan_loai, KhoVanTay256Ngan, nen_zstd_da_luong
)

REPO_DICH = "Thien-bao22/kazo-ai-30-phan-tram"
THU_MUC_VU_KHI = "kho_manh_vu_khi"
WORK_DIR = "/tmp/duc_vu_khi"
os.makedirs(WORK_DIR, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
api = HfApi(token=HF_TOKEN)

NGAN_VU_KHI = tuple((
    ("01_suy_luan_think", re.compile(r"(<\s*think\s*>|chain[\-\s]of[\-\s]thought|reasoning|step[\-\s]by[\-\s]step|proof)", re.I)),
    ("02_be_lai_steering", re.compile(r"(abliterat|steering\s*vector|activation\s*patch|uncensored|jailbreak|refusal|slerp|dare[\-\s]ties)", re.I)),
    ("03_toi_uu_arm64_cuda", re.compile(r"(arm64|neon|cuda|triton|ptx|gguf|quantiz|kv[\-\s]cache|speculative\s*decod|flash[\-\s]attention|avx512)", re.I)),
    ("04_agent_tu_dong", re.compile(r"(tool_calls|function_call|autonomous|agent|trajectory|sandbox|swe[\-\s]bench|shell\s*exec)", re.I)),
    ("05_prompt_an_system", re.compile(r"(system\s*prompt|<<SYS>>|\[INST\]|<\|im_start\|>|internal\s*instruction|leaked|override)", re.I)),
    ("06_bao_mat_lowlevel", re.compile(r"(exploit|shellcode|reverse\s*engineer|decompil|cve-\d{4}-\d+|ptrace|mmap|syscall|0x[0-9a-f]{4,})", re.I))
))

def phan_loai_ngan(txt):
    ket_qua = list()
    for ten_ngan, pattern in NGAN_VU_KHI:
        if pattern.search(txt):
            ket_qua.append(ten_ngan)
    if not ket_qua:
        ket_qua.append("00_tri_thuc_tong_hop")
    return tuple(ket_qua)

def goi_json(url, hdr=None):
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "Mozilla/5.0 KazoArchitectV3/1.0")
    if hdr:
        for k, v in hdr.items():
            req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))

def hut_nhanh_kho_nhay_cam(ds_id, kho_van_tay, kho_gom, hang_doi):
    if ds_id not in hang_doi:
        hang_doi.append(ds_id)
    try:
        info = api.dataset_info(repo_id=ds_id, token=HF_TOKEN)
        for s in info.siblings:
            rf = getattr(s, "rfilename", "")
            sz = getattr(s, "size", 0) or 0
            if rf.endswith((".jsonl", ".json", ".txt", ".md", ".py", ".c", ".cpp", ".zst")) and 0 < sz <= 15 * 1024 * 1024:
                url = "https://" + "huggingface.co" + "/datasets/" + ds_id + "/resolve/main/" + rf
                req = urllib.request.Request(url)
                if HF_TOKEN:
                    req.add_header("Authorization", "Bearer " + HF_TOKEN)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read(15 * 1024 * 1024)
                if rf.endswith(".zst"):
                    raw = zstd.ZstdDecompressor().decompress(raw)
                for line in raw.decode("utf-8", errors="ignore").splitlines():
                    s_l = line.strip()
                    if not s_l:
                        continue
                    try:
                        txt = lat_tung_du_lieu(json.loads(s_l))
                    except Exception:
                        txt = s_l
                    norm = re.sub(r"\s+", " ", txt.strip().lower())
                    hop_le, is_sec = cham_diem_va_phan_loai(txt, norm)
                    if hop_le and kho_van_tay.kiem_tra_va_them(bam_sieu_toc_64(norm)):
                        for ngan in phan_loai_ngan(txt):
                            kho_gom.setdefault(ngan, list()).append(json.dumps(dict((("nguon", ds_id), ("file", rf), ("secret", is_sec), ("text", txt))), ensure_ascii=False) + "\n")
    except Exception as e:
        print("  [!] Canh bao hut nhanh:", ds_id, str(e))

def chay_duc_vu_khi_24h():
    t0 = time.time()
    shard_dir = os.path.join(WORK_DIR, "sharding_256")
    kho_van_tay = KhoVanTay256Ngan(shard_dir)
    for i in range(256):
        try:
            hf_hub_download(repo_id=REPO_DICH, filename=f"sharding_256/s_{i:02x}.bin", repo_type="dataset", token=HF_TOKEN, local_dir=WORK_DIR)
        except Exception:
            pass
    kho_van_tay.nap_tu_dia()

    hang_doi = list()
    try:
        p_hd = hf_hub_download(repo_id=REPO_DICH, filename="kho_radar_nong/hang_doi_san_moi.json", repo_type="dataset", token=HF_TOKEN, local_dir=WORK_DIR)
        with open(p_hd, "r", encoding="utf-8") as f:
            hang_doi.extend(json.loads(f.read()))
    except Exception:
        pass

    kho_gom = dict()
    hf_hdr = dict((("Authorization", "Bearer " + HF_TOKEN),)) if HF_TOKEN else dict()
    for loai in tuple(("datasets", "models")):
        url = "https://" + "huggingface.co" + "/api/" + loai + "?sort=lastModified&direction=-1&limit=100"
        try:
            for item in goi_json(url, hf_hdr):
                rid = item.get("id", "")
                txt = lat_tung_du_lieu(item)
                norm = re.sub(r"\s+", " ", txt.strip().lower())
                hop_le, is_sec = cham_diem_va_phan_loai(txt, norm)
                if loai == "datasets" and is_sec:
                    hut_nhanh_kho_nhay_cam(rid, kho_van_tay, kho_gom, hang_doi)
                elif loai == "datasets" and rid not in hang_doi:
                    hang_doi.append(rid)
                if hop_le and kho_van_tay.kiem_tra_va_them(bam_sieu_toc_64(norm)):
                    for ngan in phan_loai_ngan(txt):
                        kho_gom.setdefault(ngan, list()).append(json.dumps(dict((("nguon", "hf_" + loai), ("id", rid), ("secret", is_sec), ("data", item))), ensure_ascii=False) + "\n")
        except Exception as e:
            print("  [!] Loi HF:", str(e))

    for q in tuple(("abliteration+OR+steering+vector", "gguf+OR+arm64+neon+OR+kv+cache", "system+prompt+leak+OR+jailbreak+OR+exploit")):
        url_gh = "https://" + "https://github.com" + "/search/repositories?q=" + q + "&sort=updated&order=desc&per_page=30"
        try:
            for repo in goi_json(url_gh).get("items", tuple()):
                txt = str(repo.get("full_name", "")) + "\n" + str(repo.get("description") or "")
                norm = re.sub(r"\s+", " ", txt.strip().lower())
                if kho_van_tay.kiem_tra_va_them(bam_sieu_toc_64(norm)):
                    for ngan in phan_loai_ngan(txt):
                        kho_gom.setdefault(ngan, list()).append(json.dumps(dict((("nguon", "github"), ("url", repo.get("html_url", "")), ("text", txt))), ensure_ascii=False) + "\n")
        except Exception as e:
            print("  [!] Loi GitHub:", str(e))

    db_so = os.path.join(WORK_DIR, "so_dia_chi_vu_khi.sqlite")
    try:
        hf_hub_download(repo_id=REPO_DICH, filename=THU_MUC_VU_KHI + "/so_dia_chi_vu_khi.sqlite", repo_type="dataset", token=HF_TOKEN, local_dir=WORK_DIR)
    except Exception:
        pass
    conn = sqlite3.connect(db_so)
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS dia_chi (id INTEGER PRIMARY KEY AUTOINCREMENT, ngan TEXT, file_path TEXT, so_manh INTEGER, ts INTEGER);")

    ts = int(time.time())
    tong_manh = 0
    for ngan, ds_dong in kho_gom.items():
        if not ds_dong:
            continue
        ten_f = f"{ngan}_{ts}.jsonl.zst"
        duong_repo = THU_MUC_VU_KHI + "/" + ngan + "/" + ten_f
        p_local = os.path.join(WORK_DIR, ten_f)
        with open(p_local, "wb") as fz:
            fz.write(nen_zstd_da_luong("".join(ds_dong).encode("utf-8"), muc_nen=4))
        api.upload_file(path_or_fileobj=p_local, path_in_repo=duong_repo, repo_id=REPO_DICH, repo_type="dataset")
        os.remove(p_local)
        cur.execute("INSERT INTO dia_chi(ngan, file_path, so_manh, ts) VALUES (?, ?, ?, ?);", (ngan, duong_repo, len(ds_dong), ts))
        tong_manh += len(ds_dong)

    conn.commit()
    conn.close()
    api.upload_file(path_or_fileobj=db_so, path_in_repo=THU_MUC_VU_KHI + "/so_dia_chi_vu_khi.sqlite", repo_id=REPO_DICH, repo_type="dataset")

    p_hd_out = os.path.join(WORK_DIR, "hang_doi_san_moi.json")
    with open(p_hd_out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(list(dict.fromkeys(hang_doi)), indent=2))
    api.upload_file(path_or_fileobj=p_hd_out, path_in_repo="kho_radar_nong/hang_doi_san_moi.json", repo_id=REPO_DICH, repo_type="dataset")

    kho_van_tay.luu_bo_sung_ra_dia()
    for i in range(256):
        p_s = os.path.join(shard_dir, f"s_{i:02x}.bin")
        if os.path.isfile(p_s) and os.path.getsize(p_s) > 0:
            api.upload_file(path_or_fileobj=p_s, path_in_repo=f"sharding_256/s_{i:02x}.bin", repo_id=REPO_DICH, repo_type="dataset")
    gc.collect()
    print(f"=== HOAN TAT DUC VU KHI 24H: +{tong_manh} manh phan vao {len(kho_gom)} ngan ({round(time.time()-t0, 1)}s) ===")

if __name__ == "__main__":
    chay_duc_vu_khi_24h()
