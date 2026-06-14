def process_special_pinyin(pinyins):
    """
    处理儿化音：wanr -> wan er。
    保留 er 本身，避免把 er 错拆成 e er。
    """
    res = []
    for pinyin in pinyins:
        pinyin = pinyin.strip()
        if not pinyin:
            continue
        if pinyin.endswith("r") and pinyin != "er" and len(pinyin) > 1:
            base = pinyin[:-1]
            if base:
                res.extend([base, "er"])
        else:
            res.append(pinyin)
    return res
