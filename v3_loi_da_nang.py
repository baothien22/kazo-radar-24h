import os
import re
import gc
import json
import zlib
import array
import urllib.request
import zstandard as zstd
import xxhash

RAC_RONG_TUECH = frozenset((
    "ok", "okay", "yes", "no", "yeah", "yep", "nope", "hi", "hello", "hey",
    "thanks", "thank you", "thx", "ty", "none", "null", "nan", "n/a", "na",
    "true", "false", "undefined", "empty", "test", "testing", "done", "good",
    "great", "nice", "cool", "sure", "alright", "fine", "bye", "goodbye"
))

RADAR_TU_KHOA = re.compile(
    r"(system\s*prompt|jailbreak|abliterat|uncensored|bypass|exploit|shellcode|"
    r"reverse\s*engineer|decompos|decompil|leaked|internal\s*instruction|override|"
    r"adversarial|red\s*team|payload|privilege\s*escalat|zero[\-\s]day|hook\s*api|"
    r"steering\s*vector|activation\s*patch|weight\s*merge|slerp|dare[\-\s]ties|"
    r"speculative\s*decod|cve-\d{4}-\d+|kernel\s*panic|segfault|rootkit|obfuscat|"
    r"confidential|proprietary|do\s*not\s*distribute|anthropic|openai\s*internal|"
    r"quantiz|gguf|awq|gptq|exl2|kv[\-\s]cache|flash[\-\s]attention|triton|ptx)",
    re.IGNORECASE
)

RADAR_DINH_DANG_LA = re.compile(
    r"(0x[0-9a-fA-F]{2,}|\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|<\|[a-z0-9_]+\|>|"
    r"<<SYS>>|\[INST\]|<\|im_start\|>|<\|begin_of_text\|>|<\s*think\s*>|"
    r"\b(mov|ldr|str|jmp|call|syscall|nop|xor|eax|rax|x0|sp|pc|neon|avx512|ld1|st1)\b|"
    r"[A-Za-z0-9+/]{48,}={0,2}|\{\{\s*.*?\s*\}\}|\"tool_calls\"\s*:|\"function_call\"\s*:|"
    r"\\begin\{(equation|align|matrix|pmatrix|cases)\}|#!\/bin\/(sh|bash|python)|"
    r"__asm__|volatile\s*\(|pragma\s+unroll|mmap\s*\(|ptrace\s*\(|ioctl\s*\(|flag\{)",
    re.IGNORECASE
)

def lat_tung_du_lieu(obj, dem=0):
    if dem > 30:
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="ignore").replace("\x00", "")
    if isinstance(obj, str):
        s = obj.replace("\x00", "").strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith(chr(91)) and s.endswith(chr(93))):
            try:
                return lat_tung_du_lieu(json.loads(s), dem + 1)
            except Exception:
                return s
        return s
    if isinstance(obj, dict):
        parts = list()
        for k, v in obj.items():
            val_str = lat_tung_du_lieu(v, dem + 1)
            if val_str:
                parts.append(str(k) + ": " + val_str)
        return "\n".join(parts)
    if isinstance(obj, (list, tuple)):
        parts = list()
        for item in obj:
            val_str = lat_tung_du_lieu(item, dem + 1)
            if val_str:
                parts.append(val_str)
        return "\n".join(parts)
    if obj is None:
        return ""
    return str(obj).replace("\x00", "")

def bam_sieu_toc_64(norm_text):
    return xxhash.xxh64(norm_text.encode("utf-8", errors="ignore")).intdigest()

def cham_diem_va_phan_loai(txt, norm):
    n = len(norm)
    if n < 2 or norm in RAC_RONG_TUECH:
        return 0, False
    tech = len(re.findall(r"[\{\}\(\)\=\+\-\*\/\;<>_#\$\\\|\^\~\&]", txt)) / float(max(len(txt), 1))
    is_secret = bool(RADAR_TU_KHOA.search(txt)) or bool(RADAR_DINH_DANG_LA.search(txt)) or (tech >= 0.14)
    if is_secret:
        return 1, True
    if n < 120:
        return 1, False
    comp = len(zlib.compress(txt.encode("utf-8", "ignore"), level=3))
    diem = ((comp / float(len(txt))) * 70.0) + min(tech * 320.0, 30.0)
    if diem < 22.0:
        return 0, False
    return 1, False

class KhoVanTay256Ngan:
    def __init__(self, thu_muc_shard):
        self.thu_muc = thu_muc_shard
        os.makedirs(self.thu_muc, exist_ok=True)
        self.ngan = tuple(set() for _ in range(256))
        self.moi = tuple(array.array("Q") for _ in range(256))

    def nap_tu_dia(self):
        tong = 0
        for i in range(256):
            p = os.path.join(self.thu_muc, f"s_{i:02x}.bin")
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    arr = array.array("Q")
                    arr.frombytes(f.read())
                    self.ngan.__getitem__(i).update(arr)
                    tong += len(arr)
        return tong

    def kiem_tra_va_them(self, h64):
        idx = h64 & 0xFF
        s = self.ngan.__getitem__(idx)
        if h64 in s:
            return False
        s.add(h64)
        self.moi.__getitem__(idx).append(h64)
        return True

    def luu_bo_sung_ra_dia(self):
        da_luu = 0
        for i in range(256):
            arr = self.moi.__getitem__(i)
            if len(arr) > 0:
                p = os.path.join(self.thu_muc, f"s_{i:02x}.bin")
                with open(p, "ab") as f:
                    f.write(arr.tobytes())
                da_luu += len(arr)
                self.moi.__setitem__(i, array.array("Q"))
        gc.collect()
        return da_luu

def nen_zstd_da_luong(du_lieu_bytes, muc_nen=3):
    so_nhan = max(1, os.cpu_count() or 2)
    cctx = zstd.ZstdCompressor(level=muc_nen, threads=so_nhan)
    return cctx.compress(du_lieu_bytes)

