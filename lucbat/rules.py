"""Luật thơ lục bát: đếm tiếng, thanh bằng/trắc, gieo vần (kiểm tra gần đúng)."""
import re
import unicodedata

# Dấu thanh: huyền, sắc, hỏi, ngã, nặng
_TONE_MARKS = {"̀", "́", "̉", "̃", "̣"}
_TRAC = {"́", "̉", "̃", "̣"}  # sắc, hỏi, ngã, nặng

_INITIALS = ["ngh", "ch", "gh", "gi", "kh", "ng", "nh", "ph", "qu", "th", "tr",
             "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "q", "r", "s", "t", "v", "x"]

_CLEAN_RE = re.compile(r"[^\w\sà-ỹđ]", re.UNICODE)


def clean_line(line: str) -> str:
    line = unicodedata.normalize("NFC", line.lower())
    line = _CLEAN_RE.sub(" ", line).replace("_", " ")
    return " ".join(line.split())


def split_tone(syllable: str):
    """Trả về (âm tiết không dấu thanh, 'bang'|'trac')."""
    d = unicodedata.normalize("NFD", syllable)
    tone = "bang"
    out = []
    for ch in d:
        if ch in _TONE_MARKS:
            if ch in _TRAC:
                tone = "trac"
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)), tone


_VOWELS = set("aăâeêioôơuưy")


def _norm_rhyme(r: str) -> str:
    # iê/yê và i/y là cùng một vần (yên = iên, ý = í)
    if r == "y":
        return "i"
    if r.startswith("yê"):
        return "iê" + r[2:]
    return r


def rhyme_of(syllable: str) -> str:
    base, _ = split_tone(syllable)
    for ini in _INITIALS:
        if not base.startswith(ini):
            continue
        rest = base[len(ini):]
        if ini == "gi":
            # "giữ" = gi+ữ nhưng "gìn" = g+in, "gì" = gi (vần i)
            if not rest:
                return "i"
            if rest[0] not in _VOWELS:
                return _norm_rhyme(base[1:])
        if rest:
            return _norm_rhyme(rest)
    return _norm_rhyme(base)


def is_bang(syllable: str) -> bool:
    return split_tone(syllable)[1] == "bang"


def check_luc_bat(lines, strict_tone=True):
    """Trả về (ok, lý_do). `lines` đã được clean_line, không rỗng."""
    n = len(lines)
    if n < 2 or n % 2:
        return False, "so_cau_le"
    words = [l.split() for l in lines]
    for i, w in enumerate(words):
        if len(w) != (6 if i % 2 == 0 else 8):
            return False, "sai_so_tieng"
    for i in range(0, n, 2):
        luc, bat = words[i], words[i + 1]
        if rhyme_of(luc[5]) != rhyme_of(bat[5]):
            return False, "sai_van_luc_bat"
        if i + 2 < n and rhyme_of(bat[7]) != rhyme_of(words[i + 2][5]):
            return False, "sai_van_bat_luc"
        if strict_tone and not (is_bang(luc[5]) and is_bang(bat[5]) and is_bang(bat[7])):
            return False, "sai_thanh"
    return True, "ok"


def segment_luc_bat(lines, strict_tone=True, min_couplets=2):
    """Cắt bài thành các đoạn liên tiếp hợp lệ (mỗi đoạn >= min_couplets cặp lục-bát).

    Một cặp hợp lệ: 6 tiếng + 8 tiếng, tiếng 6 câu lục vần tiếng 6 câu bát;
    hai cặp nối nhau khi tiếng 8 câu bát vần tiếng 6 câu lục kế tiếp.
    """
    words = [l.split() for l in lines]
    runs, cur = [], []
    i = 0
    while i + 1 < len(words):
        luc, bat = words[i], words[i + 1]
        ok = (len(luc) == 6 and len(bat) == 8
              and rhyme_of(luc[5]) == rhyme_of(bat[5])
              and (not strict_tone or (is_bang(luc[5]) and is_bang(bat[5]) and is_bang(bat[7]))))
        if ok and cur and rhyme_of(cur[-1][1].split()[7]) != rhyme_of(luc[5]):
            if len(cur) >= min_couplets:
                runs.append(cur)
            cur = []
        if ok:
            cur.append((lines[i], lines[i + 1]))
            i += 2
        else:
            if len(cur) >= min_couplets:
                runs.append(cur)
            cur = []
            i += 1  # lệch nhịp: thử lại từ câu kế tiếp
    if len(cur) >= min_couplets:
        runs.append(cur)
    return ["\n".join(l for pair in run for l in pair) for run in runs]
