"""Gujarati Grapheme-to-Phoneme (G2P) converter for smol-gujju-tts.

Phoneme inventory P (42 symbols, index 0 = silence):
  Vowels (10): @ (અ), A (આ), i (ઇ/ઈ), u (ઉ/ઊ), e (એ), E (ઍ), o (ઓ), O (ઑ), Y (ઐ), W (ઔ)
  Velars (4):  k (ક), K (ખ), g (ગ), G (ઘ)
  Palatals (4):c (ચ), C (છ), j (જ), J (ઝ)
  Retroflex(5):T (ટ), X (ઠ), D (ડ), Q (ઢ), N (ણ)
  Dentals (5): t (ત), F (થ), d (દ), Z (ધ), n (ન)
  Labials (5): p (પ), f (ફ), b (બ), B (ભ), m (મ)
  Sonorant(5): y (ય), r (ર), l (લ), L (ળ), v (વ)
  Fricat. (3): S (શ/ષ), s (સ), h (હ)
"""

P = " @AiueEoOYWkKgGcCjJTXDQNtFZdnpfbBmyrlLvSsh"
V = "@AiueEoOYW"

assert len(P) == len(set(P)) == 42, f"Bad P: {len(P)} {len(set(P))}"

IND_VOWELS = {
    "\u0a85": "@",  # અ
    "\u0a86": "A",  # આ
    "\u0a87": "i",  # ઇ
    "\u0a88": "i",  # ઈ
    "\u0a89": "u",  # ઉ
    "\u0a8a": "u",  # ઊ
    "\u0a8b": "ru", # ઋ
    "\u0a8d": "E",  # ઍ
    "\u0a8f": "e",  # એ
    "\u0a90": "Y",  # ઐ
    "\u0a91": "O",  # ઑ
    "\u0a93": "o",  # ઓ
    "\u0a94": "W",  # ઔ
}

MATRAS = {
    "\u0abe": "A",  # ા
    "\u0abf": "i",  # િ
    "\u0ac0": "i",  # ી
    "\u0ac1": "u",  # ુ
    "\u0ac2": "u",  # ૂ
    "\u0ac3": "ru", # ૃ
    "\u0ac4": "ru", # ૄ
    "\u0ac5": "E",  # ૅ
    "\u0ac7": "e",  # ે
    "\u0ac8": "Y",  # ૈ
    "\u0ac9": "O",  # ૉ
    "\u0acb": "o",  # ો
    "\u0acc": "W",  # ૌ
}

CONSONANTS = {
    "\u0a95": "k", "\u0a96": "K", "\u0a97": "g", "\u0a98": "G", "\u0a99": "n",
    "\u0a9a": "c", "\u0a9b": "C", "\u0a9c": "j", "\u0a9d": "J", "\u0a9e": "n",
    "\u0a9f": "T", "\u0aa0": "X", "\u0aa1": "D", "\u0aa2": "Q", "\u0aa3": "N",
    "\u0aa4": "t", "\u0aa5": "F", "\u0aa6": "d", "\u0aa7": "Z", "\u0aa8": "n",
    "\u0aaa": "p", "\u0aab": "f", "\u0aac": "b", "\u0aad": "B", "\u0aae": "m",
    "\u0aaf": "y", "\u0ab0": "r", "\u0ab2": "l", "\u0ab3": "L", "\u0ab5": "v",
    "\u0ab6": "S", "\u0ab7": "S", "\u0ab8": "s", "\u0ab9": "h",
}

HALANT = "\u0acd"
ANUSVARA = "\u0a82"
CHANDRABINDU = "\u0a81"
VISARGA = "\u0a83"
NUKTA = "\u0abc"

DIGITS_GU = {
    "0": "Suny@", "1": "ek", "2": "be", "3": "tr@N", "4": "cAr",
    "5": "pAnc", "6": "C@", "7": "sAt", "8": "AX", "9": "n@v",
    "\u0ae6": "Suny@", "\u0ae7": "ek", "\u0ae8": "be", "\u0ae9": "tr@N", "\u0aea": "cAr",
    "\u0aeb": "pAnc", "\u0aec": "C@", "\u0aed": "sAt", "\u0aee": "AX", "\u0aef": "n@v",
}

ROMAN_RULES = {
    "ngh": "nG", "chh": "C", "kh": "K", "gh": "G", "ch": "c", "jh": "J",
    "th": "F", "dh": "Z", "ph": "f", "bh": "B", "sh": "S",
    "aa": "A", "ee": "i", "ii": "i", "oo": "u", "uu": "u",
    "ai": "Y", "au": "W", "ng": "n", "ny": "n",
    "a": "@", "e": "e", "i": "i", "o": "o", "u": "u",
    "k": "k", "g": "g", "c": "c", "j": "j", "t": "t", "d": "d",
    "n": "n", "p": "p", "f": "f", "b": "b", "m": "m",
    "y": "y", "r": "r", "l": "l", "v": "v", "w": "v", "s": "s", "h": "h",
    "z": "j", "q": "k", "x": "ks",
}
ROMAN_WORDS = {"cho": "Co", "chho": "Co", "che": "Ce", "chhe": "Ce", "chu": "Cu", "chhu": "Cu", "bhai": "BAi", "mota": "moTA", "kyare": "kyAre", "bau": "b@hu", "bauj": "b@huj", "pohchisu": "p@honciSu"}

WEAK_WORDS = frozenset({
    "ne", "mA", "Fi", "no", "ni", "nu", "nA", "ke", "to", "p@N",
    "Ce", "h@tu", "h@tA", "h@ti", "@ne", "e", "@", "j", "j@",
})


def _nasal_for(next_cons):
    if next_cons in "pfbBm":
        return "m"
    if next_cons in "TXDQN":
        return "N"
    return "n"


def gujarati_word_to_phones(word):
    """Convert a single Gujarati-script word to a phoneme string in P."""
    tokens = []  # [kind, sym, explicit_or_clustered]
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        # Special conjunct જ્ઞ -> gn
        if ch == "\u0a9c" and i + 2 < n and word[i + 1] == HALANT and word[i + 2] == "\u0a9e":
            tokens.append(["C", "g", True])
            tokens.append(["C", "n", False])
            i += 3
            if i < n and word[i] == HALANT:
                tokens[-1][2] = True
                i += 1
            elif i < n and word[i] in MATRAS:
                for c in MATRAS[word[i]]:
                    tokens.append(["V" if c in V else "C", c, True])
                i += 1
            else:
                tokens.append(["V", "@", False])
            continue

        if ch in CONSONANTS:
            c = CONSONANTS[ch]
            i += 1
            if i < n and word[i] == NUKTA:
                i += 1
            if i < n and word[i] == HALANT:
                tokens.append(["C", c, True])
                i += 1
            elif i < n and word[i] in MATRAS:
                tokens.append(["C", c, False])
                for s in MATRAS[word[i]]:
                    tokens.append(["V" if s in V else "C", s, True])
                i += 1
            else:
                tokens.append(["C", c, False])
                tokens.append(["V", "@", False])
        elif ch in IND_VOWELS:
            for s in IND_VOWELS[ch]:
                tokens.append(["V" if s in V else "C", s, True])
            i += 1
        elif ch in (ANUSVARA, CHANDRABINDU):
            tokens.append(["N", "n", True])
            i += 1
        elif ch == VISARGA:
            tokens.append(["C", "h", True])
            i += 1
        else:
            i += 1

    if not tokens:
        return ""

    # Resolve anusvara: homorganic nasal before a consonant; drop pure vowel-nasalization at word end
    resolved = []
    for idx, tok in enumerate(tokens):
        if tok[0] == "N":
            nxt = None
            for k in range(idx + 1, len(tokens)):
                if tokens[k][0] == "C":
                    nxt = tokens[k][1]
                    break
            if nxt is not None:
                resolved.append(["C", _nasal_for(nxt), True])
            # else: word-final anusvara in Gujarati is subtle vowel nasalization, not a hard /n/
        else:
            resolved.append(tok)
    tokens = resolved

    if not tokens:
        return ""

    # Gujarati schwa deletion rules (right-to-left medial deletion):
    vowel_indices = [idx for idx, t in enumerate(tokens) if t[0] == "V"]
    keep = [True] * len(tokens)
    if len(vowel_indices) >= 2 and tokens[-1][0] == "V" and tokens[-1][1] == "@" and not tokens[-1][2]:
        is_cluster = len(tokens) >= 3 and tokens[-2][0] == "C" and tokens[-3][0] == "C" and tokens[-3][2]
        if not is_cluster:
            keep[-1] = False

    # Right-to-left medial schwa deletion in V C @ C V
    for idx in range(len(tokens) - 3, 1, -1):
        if not keep[idx]:
            continue
        if tokens[idx][0] == "V" and tokens[idx][1] == "@" and not tokens[idx][2]:
            prev_is_c = tokens[idx - 1][0] == "C" and not tokens[idx - 1][2]
            prev2_is_v = tokens[idx - 2][0] == "V" and keep[idx - 2]
            next_is_c = tokens[idx + 1][0] == "C" and not tokens[idx + 1][2]
            next2_is_v = tokens[idx + 2][0] == "V" and keep[idx + 2]
            # Don't create triple consonants
            prev3_is_c = idx >= 3 and tokens[idx - 3][0] == "C"
            if prev_is_c and prev2_is_v and next_is_c and next2_is_v:
                if tokens[idx - 1][1] != "h":
                    keep[idx] = False

    out = "".join(t[1] for t, k in zip(tokens, keep) if k)
    return "".join(c for c in out if c in P[1:])


def roman_word_to_phones(word):
    w = word.lower()
    if w in ROMAN_WORDS:
        return ROMAN_WORDS[w]
    out = []
    i = 0
    while i < len(w):
        if w[i:] == "ai":
            out.append("Ai")
            break
        if i == len(w) - 1 and w[i] == "a" and len(w) > 1:
            out.append("A")
            break
        matched = False
        for k in (3, 2, 1):
            if w[i : i + k] in ROMAN_RULES:
                out.append(ROMAN_RULES[w[i : i + k]])
                i += k
                matched = True
                break
        if not matched:
            i += 1
    return "".join(out)


def read_word(word):
    if word in DIGITS_GU:
        return DIGITS_GU[word]
    if any("\u0a80" <= c <= "\u0aff" for c in word):
        return gujarati_word_to_phones(word)
    return roman_word_to_phones(word)


def phrases(text):
    ws = []
    w = ""
    for c in text.strip() + ".":
        if ("\u0a80" <= c <= "\u0aff" and not ("\u0ae6" <= c <= "\u0aef")) or ("a" <= c.lower() <= "z"):
            w += c
        else:
            if w:
                ws.append(w)
                w = ""
            if c in DIGITS_GU:
                ws.append(c)
            if ws and (c in ".,!?;:\n\u0964\u0965" or len(ws) > 26):
                punc = "?" if c == "?" else "," if c in ",;:" else "."
                yield ws, punc
                ws = []


def phones(ws):
    result = []
    for j, w in enumerate(ws):
        p = read_word(w)
        if not p:
            continue
        vs = [i for i, c in enumerate(p) if c in V]
        k = next((i for i in vs if p[i] != "@"), vs[0] if vs else 0)
        weak = p in WEAK_WORDS
        for i, c in enumerate(p):
            def dist(x):
                return abs(x - i) + 0.3 * (x < i)
            stress = abs(k - i) <= 2 and p[k] != "@" and all(dist(x) >= dist(k) for x in vs[:4])
            result.append((
                P.index(c),
                (i == 0) - 0.5,
                (i + 1 == len(p)) - 0.5,
                stress - 0.5,
                j == len(ws) - 1,
                weak,
                i == k,
                j,
            ))
    return result


if __name__ == "__main__":
    samples = [
        "કેમ છો? મજામાં?",
        "ગુજરાત ભારતનું એક સુંદર રાજ્ય છે.",
        "નમસ્તે, હું નાનું ગુજરાતી વોઇસ મોડેલ છું.",
        "આજે હવામાન બહુ સરસ છે.",
        "સમજવું અને કરવું",
    ]
    for s in samples:
        for ws, punc in phrases(s):
            print(s, "->", " ".join(read_word(w) for w in ws) + punc)
