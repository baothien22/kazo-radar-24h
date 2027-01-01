import os
import sys
import re
import time
import json
import urllib.request
import xml.etree.ElementTree as ET
from huggingface_hub import HfApi, hf_hub_download
from v3_loi_da_nang import (
    lat_tung_du_lieu, bam_sieu_toc_64,
    cham_diem_va_phan_loai, KhoVanTay256Ngan, nen_zstd_da_luong
)

REPO_DICH = "Thien-bao22/kazo-ai-30-phan-tram"
THU_MUC_RADAR = "kho_radar_nong"
WORK_DIR = "/tmp/radar_v3"
os.makedirs(WORK_DIR, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
api = HfApi(token=HF_TOKEN)

def goi_api_json(url, extra_headers=None):
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "Mozilla/5.0 KazoRadarV3/1.0")
    if extra_headers:
        for hk, hv in extra_headers.items():
            req.add_header(hk, hv)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))

def san_hf_moi_nhat(kho_van_tay, ket_qua_tin, hang_doi_ds):
    hf_hdr = dict((("Authorization", "Bearer " + HF_TOKEN),)) if HF_TOKEN else dict()
    for loai in tuple(("datasets", "models")):
        url = "https://" + "huggingface.co" + "/api/" + loai + "?sort=lastModified&direction=-1&limit=100"
        try:
            ds = goi_api_json(url, hf_hdr)
            for item in ds:
                rid = item.get("id", "")
                if not rid:
                    continue
                txt = lat_tung_du_lieu(item)
                norm = re.sub(r"\s+", " ", txt.strip().lower())
                hop_le, is_secret = cham_diem_va_phan_loai(txt, norm)
                if loai == "datasets":
                    downloads = item.get("downloads", 0)
                    likes = item.get("likes", 0)
                    if (downloads >= 3 or likes >= 1 or is_secret) and rid not in hang_doi_ds:
                        hang_doi_ds.append(rid)
                h64 = bam_sieu_toc_64(norm)
                if hop_le and kho_van_tay.kiem_tra_va_them(h64):
                    ket_qua_tin.append(json.dumps(dict((("nguon", "hf_" + loai), ("id", rid), ("secret", is_secret), ("data", item))), ensure_ascii=False) + "\n")
        except Exception as e:
            print("  [!] Loi san HF", loai, ":", str(e))

def san_github_moi_nhat(kho_van_tay, ket_qua_tin):
    truy_van = tuple((
        "llm+abliteration+OR+activation+steering+OR+speculative+decoding",
        "gguf+quantization+OR+arm64+neon+inference+OR+kv+cache",
        "autonomous+agent+exploit+OR+system+prompt+leak+OR+jailbreak"
    ))
    for q in truy_van:
        url = "https://" + "github.com" + "/search/repositories?q=" + q + "&sort=updated&order=desc&per_page=30"
        try:
            data = goi_api_json(url)
            for repo in data.get("items", tuple()):
                full_name = repo.get("full_name", "")
                desc = str(repo.get("description") or "")
                topics = " ".join(repo.get("topics", tuple()))
                txt = full_name + "\n" + desc + "\n" + topics
                norm = re.sub(r"\s+", " ", txt.strip().lower())
                h64 = bam_sieu_toc_64(norm)
                if kho_van_tay.kiem_tra_va_them(h64):
                    ket_qua_tin.append(json.dumps(dict((("nguon", "github"), ("repo", full_name), ("url", repo.get("html_url", "")), ("desc", desc))), ensure_ascii=False) + "\n")
        except Exception as e:
            print("  [!] Loi san GitHub:", str(e))

def san_arxiv_va_tin_ai(kho_van_tay, ket_qua_tin):
    url_arxiv = "http://" + "export.arxiv.org" + "/api/query?search_query=cat:cs.CL+OR+cat:cs.AI+OR+cat:cs.CR&sortBy=submittedDate&sortOrder=descending&max_results=80"
    try:
        req = urllib.request.Request(url_arxiv)
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_raw = resp.read()
        root = ET.fromstring(xml_raw)
        atom_uri = "http://" + "www.w3.org" + "/2005/Atom"
        ns = dict((("a", atom_uri),))
        for entry in root.findall("a:entry", ns):
            title_el = entry.find("a:title", ns)
            sum_el = entry.find("a:summary", ns)
            id_el = entry.find("a:id", ns)
            t_str = title_el.text.strip() if title_el is not None and title_el.text else ""
            s_str = sum_el.text.strip() if sum_el is not None and sum_el.text else ""
            link_str = id_el.text.strip() if id_el is not None and id_el.text else ""
            txt = t_str + "\n" + s_str
            norm = re.sub(r"\s+", " ", txt.strip().lower())
            hop_le, is_secret = cham_diem_va_phan_loai(txt, norm)
            h64 = bam_sieu_toc_64(norm)
            if hop_le and kho_van_tay.kiem_tra_va_them(h64):
                ket_qua_tin.append(json.dumps(dict((("nguon", "arxiv"), ("url", link_str), ("secret", is_secret), ("text", txt))), ensure_ascii=False) + "\n")
    except Exception as e:
        print("  [!] Loi san ArXiv:", str(e))

    nguon_web_ai = tuple((
        "https://" + "hnrss.org" + "/newest?q=LLM+OR+AI+OR+model+OR+CUDA",
        "https://" + "reddit.com" + "/r/LocalLLaMA/new/.rss",
        "https://" + "reddit.com" + "/r/MachineLearning/new/.rss"
    ))
    for u in nguon_web_ai:
        try:
            req = urllib.request.Request(u)
            req.add_header("User-Agent", "Mozilla/5.0 KazoBot/3.0")
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read(4 * 1024 * 1024).decode("utf-8", errors="ignore")
            clean_txt = re.sub(r"<[^>]+>", "\n", raw)
            for block in clean_txt.split("\n"):
                s = block.strip()
                norm = re.sub(r"\s+", " ", s.lower())
                hop_le, is_secret = cham_diem_va_phan_loai(s, norm)
                if hop_le and kho_van_tay.kiem_tra_va_them(bam_sieu_toc_64(norm)):
                    ket_qua_tin.append(json.dumps(dict((("nguon", "web_ai"), ("url", u), ("secret", is_secret), ("text", s))), ensure_ascii=False) + "\n")
        except Exception as e:
            print("  [!] Canh bao tin web AI:", u, str(e))

def chay_radar_24h():
    t0 = time.time()
    shard_dir = os.path.join(WORK_DIR, "sharding_256")
    kho_van_tay = KhoVanTay256Ngan(shard_dir)
    for i in range(256):
        try:
            hf_hub_download(repo_id=REPO_DICH, filename=f"sharding_256/s_{i:02x}.bin", repo_type="dataset", token=HF_TOKEN, local_dir=WORK_DIR)
        except Exception:
            pass
    kho_van_tay.nap_tu_dia()

    hang_doi_ds = list()
    try:
        p_hd = hf_hub_download(repo_id=REPO_DICH, filename=THU_MUC_RADAR + "/hang_doi_san_moi.json", repo_type="dataset", token=HF_TOKEN, local_dir=WORK_DIR)
        with open(p_hd, "r", encoding="utf-8") as f:
            hang_doi_ds.extend(json.loads(f.read()))
    except Exception:
        pass

    ket_qua_tin = list()
    san_hf_moi_nhat(kho_van_tay, ket_qua_tin, hang_doi_ds)
    san_github_moi_nhat(kho_van_tay, ket_qua_tin)
    san_arxiv_va_tin_ai(kho_van_tay, ket_qua_tin)

    ts = int(time.time())
    if ket_qua_tin:
        ten_tin = f"radar_nong_{ts}.jsonl.zst"
        p_tin = os.path.join(WORK_DIR, ten_tin)
        with open(p_tin, "wb") as ft:
            ft.write(nen_zstd_da_luong("".join(ket_qua_tin).encode("utf-8"), muc_nen=3))
        api.upload_file(path_or_fileobj=p_tin, path_in_repo=THU_MUC_RADAR + "/" + ten_tin, repo_id=REPO_DICH, repo_type="dataset")
        os.remove(p_tin)

    p_hd_out = os.path.join(WORK_DIR, "hang_doi_san_moi.json")
    with open(p_hd_out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(list(dict.fromkeys(hang_doi_ds)), indent=2))
    api.upload_file(path_or_fileobj=p_hd_out, path_in_repo=THU_MUC_RADAR + "/hang_doi_san_moi.json", repo_id=REPO_DICH, repo_type="dataset")

    kho_van_tay.luu_bo_sung_ra_dia()
    for i in range(256):
        p_s = os.path.join(shard_dir, f"s_{i:02x}.bin")
        if os.path.isfile(p_s) and os.path.getsize(p_s) > 0:
            api.upload_file(path_or_fileobj=p_s, path_in_repo=f"sharding_256/s_{i:02x}.bin", repo_id=REPO_DICH, repo_type="dataset")
    print(f"=== RADAR 24H HOAN TAT: +{len(ket_qua_tin)} tin moi | Hang doi HF: {len(hang_doi_ds)} kho ({round(time.time()-t0, 1)}s) ===")

if __name__ == "__main__":
    chay_radar_24h()
