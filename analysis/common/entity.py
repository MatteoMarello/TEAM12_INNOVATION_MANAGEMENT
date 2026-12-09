"""Team 12 · Step 2 v2 · Who is the applicant? Three layers of entity resolution.

Layer 1  PSN name (EPO/K.U. Leuven PATSTAT Standardised Name), as delivered by PATSTAT.
Layer 2  Generic lexical key (any sector): NFKC + accents + punctuation + legal forms (multi-country list).
         For organisations that are not universities/research bodies, a "brand key" also merges names that
         share their distinctive leading token(s) (e.g. TOYOTA MOTOR + TOYOTA INDUSTRIES), never on generic
         or geographic tokens (STATE, CHINA, BEIJING, GENERAL, ...). Tested on the course gold standard.
Layer 3  Sector rules (groups.py): verified corporate groups (State Grid and its provincial companies, NARI,
         China Southern Power Grid, Huaneng, Panasonic/Sanyo, ...), each with a public source.
The full person -> entity mapping is exported for review (applicant_mapping.csv) and can be overridden by hand.
"""
import re
import unicodedata
import numpy as np
import pandas as pd

LEGAL = set("""INC INCORPORATED CORP CORPORATION CO COMPANY COMPANIES LTD LIMITED LLC LLP LP PLC GMBH MBH AG KG KGAA SE SA SAS SARL
SPA SRL SNC BV NV AB AS ASA APS OY OYJ KK KABUSHIKI KAISHA YUGEN GOSHI LTDA PTY PTE BHD SDN AKTIENGESELLSCHAFT GESELLSCHAFT
AKTIEBOLAG AKTIESELSKAB HOLDING HOLDINGS GROUP GRP CORPORATE INCORPORATION ULC CIA CV SAB DE SL SLU SOCIETA PER AZIONI
RESPONSABILITA LIMITATA SOCIETE ANONYME UNIPERSONALE""".split())
# multi-character CJK legal forms (after NFKC)
CJK_LEGAL = ["株式会社", "有限会社", "合同会社", "有限公司", "股份有限公司", "有限责任公司", "公司", "주식회사"]
LEADING_NOISE = ["SOCIETE DITE", "THE "]
GENERIC = set("""STATE NATIONAL GENERAL INTERNATIONAL GLOBAL WORLD UNITED AMERICAN AMERICA EUROPEAN EURO ASIA ASIAN PACIFIC
CHINA CHINESE JAPAN JAPANESE KOREA KOREAN GERMAN DEUTSCHE FRENCH BRITISH ITALIAN INDIAN CANADIAN AUSTRALIAN SWISS DUTCH
NORTH SOUTH EAST WEST NORTHERN SOUTHERN EASTERN WESTERN CENTRAL NORTHEAST NORTHWEST SOUTHEAST SOUTHWEST NEW ADVANCED
BEIJING SHANGHAI TIANJIN CHONGQING SHENZHEN GUANGZHOU HANGZHOU NANJING WUHAN XIAN XI AN CHENGDU SUZHOU HEFEI JINAN QINGDAO
DALIAN SHENYANG HARBIN CHANGSHA ZHENGZHOU KUNMING FUZHOU XIAMEN NINGBO WUXI CHANGZHOU NANTONG DONGGUAN FOSHAN ZHUHAI
JIANGSU ZHEJIANG GUANGDONG SHANDONG HENAN HEBEI HUBEI HUNAN ANHUI FUJIAN JIANGXI SICHUAN YUNNAN GUIZHOU SHAANXI SHANXI
GANSU QINGHAI LIAONING JILIN HEILONGJIANG HAINAN GUANGXI XINJIANG TIBET NINGXIA INNER MONGOLIA TAIWAN HONG KONG MACAU
TOKYO OSAKA SEOUL TAIXING YIBIN ELECTRIC ELECTRICAL ELECTRONIC ELECTRONICS ENERGY ENERGIES POWER POWERS TECHNOLOGY TECHNOLOGIES TECH
ENGINEERING INDUSTRIAL INDUSTRIES INDUSTRY SYSTEMS SYSTEM SOLUTIONS SOLUTION SCIENCE SCIENCES RESEARCH DEVELOPMENT
MANUFACTURING SERVICE SERVICES ENTERPRISE ENTERPRISES INNOVATION INNOVATIONS SMART GREEN NEW SOLAR WIND BATTERY BATTERIES
STORAGE GRID MATERIAL MATERIALS CHEMICAL CHEMICALS MOTOR MOTORS AUTOMOTIVE TRADING INVESTMENT DIGITAL DATA NETWORK
INSTITUTE UNIVERSITY ACADEMY COLLEGE LABORATORY LAB CENTER CENTRE FOUNDATION SCHOOL HOSPITAL DEPARTMENT MINISTRY OFFICE
APPLIED AND OF FOR IN THE
SHIJIAZHUANG TANGSHAN QINHUANGDAO HANDAN XINGTAI BAODING ZHANGJIAKOU CHENGDE CANGZHOU LANGFANG HENGSHUI TAIYUAN DATONG YANGQUAN
CHANGZHI JINCHENG SHUOZHOU JINZHONG YUNCHENG XINZHOU LINFEN LVLIANG LULIANG HOHHOT HUHHOT BAOTOU WUHAI CHIFENG TONGLIAO ORDOS ERDOS
HULUNBUIR BAYANNUR ULANQAB ANSHAN FUSHUN BENXI DANDONG JINZHOU YINGKOU FUXIN LIAOYANG PANJIN TIELING HULUDAO CHANGCHUN SIPING
LIAOYUAN TONGHUA BAISHAN SONGYUAN BAICHENG YANBIAN QIQIHAR JIXI HEGANG SHUANGYASHAN DAQING YICHUN JIAMUSI QITAIHE MUDANJIANG HEIHE
SUIHUA XUZHOU LIANYUNGANG HUAIAN YANCHENG YANGZHOU ZHENJIANG TAIZHOU SUQIAN JIANGYIN KUNSHAN ZHANGJIAGANG CHANGSHU LIYANG YIXING
TAICANG DANYANG WENZHOU JIAXING HUZHOU SHAOXING JINHUA QUZHOU ZHOUSHAN LISHUI YIWU CIXI YUYAO HAINING WUHU BENGBU HUAINAN MAANSHAN
HUAIBEI TONGLING ANQING HUANGSHAN CHUZHOU FUYANG LUAN BOZHOU CHIZHOU XUANCHENG PUTIAN SANMING QUANZHOU ZHANGZHOU NANPING LONGYAN
NINGDE NANCHANG JINGDEZHEN PINGXIANG JIUJIANG XINYU YINGTAN GANZHOU SHANGRAO ZIBO ZAOZHUANG DONGYING YANTAI WEIFANG JINING TAIAN
WEIHAI RIZHAO LINYI DEZHOU LIAOCHENG BINZHOU HEZE LAIWU KAIFENG LUOYANG PINGDINGSHAN ANYANG HEBI XINXIANG JIAOZUO PUYANG XUCHANG
LUOHE SANMENXIA NANYANG SHANGQIU XINYANG ZHOUKOU ZHUMADIAN JIYUAN HUANGSHI SHIYAN YICHANG XIANGYANG XIANGFAN EZHOU JINGMEN XIAOGAN
JINGZHOU HUANGGANG XIANNING SUIZHOU ENSHI ZHUZHOU XIANGTAN HENGYANG SHAOYANG YUEYANG CHANGDE ZHANGJIAJIE YIYANG CHENZHOU YONGZHOU
HUAIHUA LOUDI LIUYANG SHAOGUAN SHANTOU JIANGMEN ZHANJIANG MAOMING ZHAOQING HUIZHOU MEIZHOU SHANWEI HEYUAN YANGJIANG QINGYUAN
ZHONGSHAN CHAOZHOU JIEYANG YUNFU NANNING LIUZHOU GUILIN WUZHOU BEIHAI FANGCHENGGANG QINZHOU GUIGANG YULIN BAISE HEZHOU HECHI
LAIBIN CHONGZUO HAIKOU SANYA DANZHOU ZIGONG PANZHIHUA LUZHOU DEYANG MIANYANG GUANGYUAN SUINING NEIJIANG LESHAN NANCHONG MEISHAN
GUANGAN DAZHOU YAAN BAZHONG ZIYANG GUIYANG LIUPANSHUI ZUNYI ANSHUN BIJIE TONGREN QUJING YUXI ZHAOTONG LIJIANG PUER LINCANG CHUXIONG
TONGCHUAN BAOJI XIANYANG WEINAN YANAN HANZHONG ANKANG SHANGLUO LANZHOU JIAYUGUAN JINCHANG BAIYIN TIANSHUI WUWEI ZHANGYE PINGLIANG
JIUQUAN QINGYANG DINGXI XINING HAIDONG GOLMUD YINCHUAN SHIZUISHAN WUZHONG GUYUAN ZHONGWEI URUMQI KARAMAY TURPAN HAMI CHANGJI KORLA
KASHGAR LHASA XIONGAN BINHAI PUDONG HAIDIAN ZHONGGUANCUN
ZHONGKE GUONENG ZHONGNENG HUAQING KEDA AUTO YELLOW RIVER""".split())  # Chinese cities: a city alone is never a brand (blind audit, Dec 2026)
RESEARCH_BODY = re.compile(r"UNIVERSIT|COLLEGE|INSTITUTE OF TECHNOLOGY|\bACADEMY\b|\bINSTITUTE\b|INSTITUT\b|LABORATOR|"
                           r"\bCNRS\b|\bCEA\b|FRAUNHOFER|\bSCHOOL\b|HOCHSCHULE|POLITECNICO|ECOLE|FOUNDATION|\bCENTRE\b|\bCENTER\b")
COMPANY_FORM = re.compile(r"\b(CO|LTD|LIMITED|INC|CORP|CORPORATION|GMBH|AG|SA|SPA|SRL|BV|NV|LLC|PLC|KK|AB|AS|OY)\b|株式会社|有限公司")
# brands shared by independent companies (keiretsu, chaebol splits, homonyms): the key keeps two tokens
KEIRETSU = {"MITSUBISHI", "SUMITOMO", "MITSUI", "FURUKAWA", "ASAHI", "TOYO", "NIPPON", "VOLVO", "TOYOTA", "HYUNDAI", "MURATA", "NISSAN",
            "SHOWA", "FUJI", "NGK", "SEKISUI", "UNIVERSAL", "LINDE", "DONGFANG", "HITACHI"}
BUSINESS_WORDS = set("""MOTOR MOTORS INDUSTRIES INDUSTRY HEAVY CHEMICAL CHEMICALS KASEI DENKI DENKO DENSHI SEIKI STEEL OIL PETROLEUM REFINING
MOBILITY AUTOMOTIVE AUTO ELECTRIC ELECTRICAL ELECTRONICS POWER ENERGY ENERGIES TECH TECHNOLOGY TECHNOLOGIES SYSTEMS SOLAR GRID BATTERY
BATTERIES STORAGE ENGINEERING GROUP HOLDINGS ROYCE CAR CARS TRUCKS GLASS PAPER PRINTING MATERIALS METALS MINING WORKS LABS NETWORKS""".split())
PERSON = re.compile(r"^[A-Z'\-]+, ?[A-Z][A-Z'\- ]+$")


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def clean_name(name):
    """Layer 2a: deterministic cleaning valid for every sector."""
    if pd.isna(name) or not str(name).strip():
        return ""
    s = unicodedata.normalize("NFKC", str(name)).upper()
    for f in CJK_LEGAL:
        s = s.replace(f, " ")
    s = strip_accents(s).replace("&", " AND ")
    s = re.sub(r"\b(?:[A-Z]\.\s*){2,}[A-Z]?\.?", lambda m: re.sub("[^A-Z]", "", m.group()) + " ", s)  # S.P.A. -> SPA
    s = re.sub(r"\([^)]*\)", " ", s)                       # (DEUTSCHLAND), (SHANGHAI) ...
    s = re.sub(r"[^\w ]", " ", s).replace("_", " ")
    for n in LEADING_NOISE:
        if s.strip().startswith(n.strip()):
            s = s.strip()[len(n.strip()):]
    words = s.split()
    while words and words[-1] in LEGAL:
        words.pop()
    while words and words[0] in LEGAL:
        words.pop(0)
    return " ".join(words)


def is_research_body(clean):
    return bool(RESEARCH_BODY.search(clean))


def brand_key(clean, organisation=True):
    """Layer 2b: leading tokens up to the first distinctive one (len >= 3, not generic). Persons and research
    bodies keep their full cleaned name (NORTH CHINA ELECTRIC POWER UNIVERSITY != NORTH CHINA UNIV OF TECHNOLOGY)."""
    if not clean or not organisation or is_research_body(clean):
        return clean
    toks = clean.split()
    if toks and toks[0] in KEIRETSU:                     # independent listed firms sharing a historical brand
        return " ".join(toks[:2])
    for i, t in enumerate(toks):
        if len(t) >= 3 and t not in GENERIC and not t.isdigit():
            return " ".join(toks[: i + 1]) if i < 3 else " ".join(toks[:3])
    return clean


def infer_type(psn_sector, clean):
    """Applicant type: PATSTAT psn_sector first; UNKNOWN/empty sectors are inferred from the name."""
    s = str(psn_sector or "").upper()
    if "UNIVERSITY" in s and "COMPANY" not in s:
        return "university"
    if "COMPANY" in s:
        return "firm"
    if "GOV" in s:
        return "government / research body"
    if "INDIVIDUAL" in s:
        return "individual"
    # UNKNOWN or empty: name rules
    if re.search(r"UNIVERSIT|COLLEGE|HOCHSCHULE|POLITECNICO", clean):
        return "university"
    if COMPANY_FORM.search(clean) and not re.search(r"ACADEMY OF SCIENCES", clean):
        return "firm"
    if re.search(r"INSTITUTE|ACADEMY|LABORATOR|FOUNDATION|AGENCY|COMMISSARIAT|CENTRE|CENTER|COUNCIL|MINISTRY", clean):
        return "government / research body"
    if PERSON.match(clean):
        return "individual"
    toks = clean.split()
    if 2 <= len(toks) <= 3 and all(t.isascii() and t.isalpha() and len(t) <= 9 for t in toks) and not set(toks) & BUSINESS_WORDS:
        return "individual"      # e.g. ZHOU XIWEI, NISHIDA AKIRA (inventor-applicants without sector)
    return "firm"


def pair_metrics(gold, pred):
    """Course convention (tutorial 11, 2.4): precision/recall/F1 on pairs of names."""
    d = pd.DataFrame({"g": np.asarray(gold), "p": np.asarray(pred)})
    pairs = lambda sizes: int((sizes * (sizes - 1) // 2).sum())
    tp = pairs(d.groupby(["g", "p"]).size()); pp = pairs(d.groupby("p").size()); gp = pairs(d.groupby("g").size())
    pr = tp / pp if pp else np.nan; rc = tp / gp if gp else np.nan
    return dict(groups=d.p.nunique(), TP=tp, FP=pp - tp, FN=gp - tp, precision=pr, recall=rc,
                F1=2 * pr * rc / (pr + rc) if pr and rc else 0.0)
