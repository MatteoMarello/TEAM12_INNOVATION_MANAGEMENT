"""Team 12 · technology segments of utility-scale electricity storage (shared by Steps 1, 2 and 3).

Families are assigned to storage technologies and enabling functions by transparent rules on title + abstract
and on CPC codes that were NOT touched by the 2026 H02J revision (multi-label: a family can be in several).
The rules were validated on two blind samples (see step1 notebook, section 3.5)."""
import re
import numpy as np
import pandas as pd

WINDOW = (2020, 2023)
PAST = (2016, 2019)

FLOW_RX = r"flow batter|redox flow|flow cell|liquid flow|all.vanadium|vanadium redox|iron.chromium flow|zinc.(?:iron|bromine) flow"
CAES_RX = r"compress\w* (?:air|gas|nitrogen|carbon dioxide|co2)|liquid air|liquefied air|\bcaes\b|\blaes\b|carbon dioxide energy storage|co2 energy storage"

SEGMENTS = [  # (segment, role, text regex, CPC prefixes, exclude-if text regex, CPC counts only if the family has no code starting with)
    # multi-label: a family can be in several segments. Rules revised after the blind validation of Dec 2026 (step 1, section 3.5).
    ("Battery energy storage (any chemistry)", "storage technology", r"batter(?:y|ies)|\bbess\b|energy storage cabinet|battery cluster|battery pack|battery rack", ("H01M10/", "H01M50/", "Y02E60/10"), None, None),
    ("Lithium-ion batteries", "storage technology", r"lithium|li-ion|li ion|lifepo|\blfp\b|\bnmc\b", ("H01M10/052", "H01M10/0525", "H01M4/58", "H01M4/505", "H01M4/525"), FLOW_RX + r"|sodium.(?:metal )?chloride|sodium.sulfur", None),
    ("Sodium & other non-lithium batteries", "storage technology", r"sodium|na-ion|zinc|nickel|lead.acid|lead.carbon|molten salt batter|\bnas\b|metal.air|iron.air|alumin\w*.ion|magnesium.ion|potassium.ion|liquid metal batter|(?:moderate and )?high.temperature batter", ("H01M10/39", "H01M10/06", "H01M10/24", "H01M12/"), FLOW_RX, None),
    ("Flow batteries", "storage technology", FLOW_RX + r"|vanadium|electrolyte tank", ("H01M8/18", "H01M8/188", "H01M8/20"), None, None),
    ("Supercapacitors", "storage technology", r"super.?capacit|ultra.?capacit|double.layer capacit|\bedlc\b|lithium.ion capacitor|hybrid capacitor", ("H01G11/",), None, ("H01M",)),
    ("Pumped hydro", "storage technology", r"pumped.storage|pumped.hydro|pump.turbine|pumped.?storage power|seawater pumped|variable.speed pump", ("F03B13/06",), CAES_RX + r"|^(?![\s\S]*(?:pump|reservoir))", None),
    ("Compressed / liquid air", "storage technology", CAES_RX + r"|air storage cavern|cryogenic energy storage", ("F02C6/16", "F15B1/02"), None, None),
    ("Thermal & Carnot batteries", "storage technology", r"thermal energy storage|heat storage|molten salt|carnot|thermal storage|phase change material|heat accumul|ice storage|cold storage|pumped thermal", ("F28D20/", "Y02E60/14", "F01K3/"), CAES_RX, None),
    ("Hydrogen / power-to-X", "storage technology", r"hydrogen (?:production|storage|energy storage|generation)|produc\w* hydrogen|electroly[sz]er|water electrolysis|electrolysis of water|power.to.gas|power.to.x|green hydrogen|hydrogen fuel cell|ammonia synthesis", ("Y02E60/32", "Y02E60/36", "C25B1/04"), FLOW_RX, None),
    ("Mechanical: flywheel & gravity", "storage technology", r"flywheel|gravity energy storage|gravitational|gravity storage|potential energy storage|solid gravity", ("H02K7/025", "F03G3/094"), None, None),
    ("Battery management & state estimation", "enabling function", r"state of charge estimat|soc estimat|state of health|\bsoh\b|battery management|\bbms\b|cell balanc|battery balanc|balancing (?:method|circuit|control)|online balanc|equaliz\w* (?:circuit|method|control)|remaining (?:useful )?life|capacity (?:fade|degradation|estimat)|internal resistance|battery monitoring|echelon|second.life|retired batter|post.use batter|recession", ("G01R31/36", "H01M10/48"), None, None),
    ("Grid control & energy management", "enabling function", r"energy management|dispatch|scheduling|frequency regulation|frequency modulation|frequency (?:support|response)|primary frequency|peak shaving|peak regulation|peak.valley|virtual power plant|microgrid|micro.grid|demand response|power prediction|forecast|capacity configuration|optimal configuration|configuration method|coordinat\w* control|regulation and control|control strategy|power (?:distribution|allocation) (?:method|strategy)|smoothing|fluctuation|optimi[sz]ation|economic|planning|automatic generation control|voltage (?:regulation|support|control)", ("G06Q50/06", "G06Q10/04", "Y04S10/"), None, None),
    ("Power conversion (PCS, inverters)", "enabling function", r"inverter|converter|power conversion|\bpcs\b|grid-forming|bidirectional dc", ("H02M",), None, None),
    ("Safety & thermal management", "enabling function", r"fire (?:protection|extinguish|suppress|fight|detect|alarm|prevent)|fire.?extinguish|fire.?fighting|thermal runaway|explosion|liquid.cool|battery cool|heat dissipation|thermal management|temperature control|safety protection|lightning|containment", ("A62C", "H01M10/6"), None, None),
    ("EV charging & V2G", "enabling function", r"vehicle-to-grid|\bv2g\b|charging station|charging pile|electric vehicle", ("B60L53/", "B60L55/"), None, None),
]


def segments(fam_text):
    """fam_text: docdb_family_id, text (title + abstract, lower case), cpc_codes. Multi-label, transparent rules."""
    out = []
    cpc = fam_text.cpc_codes.fillna("").str.replace(" ", "")
    for name, role, rx, prefixes, exclude, cpc_unless in SEGMENTS:
        by_text = fam_text.text.str.contains(rx, regex=True)
        by_cpc = cpc.apply(lambda s: any(p in s for p in prefixes))
        if cpc_unless:                               # e.g. H01G11 counts as supercapacitor only without battery (H01M) codes
            by_cpc &= ~cpc.apply(lambda s: any(("|" + p) in ("|" + s) for p in cpc_unless))
        keep = by_text | by_cpc
        if exclude:
            keep &= ~fam_text.text.str.contains(exclude, regex=True)
        hit = fam_text.loc[keep, ["docdb_family_id"]].assign(segment=name, role=role)
        out.append(hit)
    return pd.concat(out, ignore_index=True)


def growth_table(links_seg, fam, key="segment"):
    f = links_seg.merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
    n_past = fam.year.between(*PAST).sum(); n_now = fam.year.between(*WINDOW).sum()
    p = f[f.year.between(*PAST)].groupby(key).docdb_family_id.nunique()
    r = f[f.year.between(*WINDOW)].groupby(key).docdb_family_id.nunique()
    t = pd.concat([p.rename("families_2016_19"), r.rename("families_2020_23")], axis=1).fillna(0).astype(int)
    t["growth_pct"] = 100 * (t.families_2020_23 / t.families_2016_19.replace(0, np.nan) - 1)
    t["share_2016_19_pct"] = 100 * t.families_2016_19 / n_past
    t["share_2020_23_pct"] = 100 * t.families_2020_23 / n_now
    t["share_change_pp"] = t.share_2020_23_pct - t.share_2016_19_pct
    return t.sort_values("families_2020_23", ascending=False)


REVISED = re.compile(r"^H02J(2101|2103|2105|2203|2207|2300|2310)|^H02J7/(4|5|6|7|8|9)\d|^H02J13/1\d|^H02J3/1[5-9]")


def cpc_main_groups(cpc):
    """CPC main group (e.g. H02J3, H01M10) and a flag for symbols touched by the 2026 H02J revision."""
    c = cpc.copy(); c["cpc"] = c.cpc.str.replace(" ", "").str.upper()
    c["main_group"] = c.cpc.str.extract(r"^([A-HY]\d{2}[A-Z]\d+)/")[0]
    c["revised_symbol"] = c.cpc.str.match(REVISED)
    return c.dropna(subset=["main_group"])


# ------------------------------------------------------------------------------------------- perimeter
# Utility-scale perimeter (team rulebook ASTRA V4, Gate U): a family is in the perimeter when its title/abstract shows a
# network, generation or stationary context, or when its technology is stationary by nature (plant architecture:
# flow batteries, pumped hydro, compressed/liquid air) or it is grid control. Ordinary cells, packs and BMS without
# such evidence, and vehicle-only devices, fall outside (rules R02, R10). Validated in validate_perimeter.py.
GRID_RX = (r"\b(?:power |electric(?:ity|al)? |smart |distribution |transmission )?grid\b|grid-(?:connected|tied|side|forming|following)|"
           r"power station|power plant|generating (?:station|plant|unit)|energy storage (?:power )?station|energy storage plant|stationary|"
           r"utility(?!\s*model)|utilities|micro-?grid|substation|renewable|photovoltaic|\bpv\b|solar|wind (?:power|turbine|farm|energy|generat)|"
           r"frequency (?:regulation|modulation|response|support|control)|primary frequency|peak (?:shaving|load|regulation|clipping)|peak-valley|valley|"
           r"dispatch|\bbess\b|power system|electric(?:ity|al)? (?:power )?(?:network|system)|power network|distribution network|"
           r"transmission (?:line|network|system)|ancillary service|demand response|virtual power plant|new energy|power generation|"
           r"load (?:balancing|shifting|leveling|levelling)|black start|islanded|island mode|power supply network")
STATIONARY_BY_NATURE = {"Flow batteries", "Pumped hydro", "Compressed / liquid air", "Grid control & energy management"}


def in_perimeter(fam_text, seg):
    """Set of family ids inside the utility-scale perimeter. fam_text: docdb_family_id + lower-case `text`;
    seg: output of segments()."""
    words = fam_text.text.str.contains(GRID_RX, regex=True)
    nature = fam_text.docdb_family_id.isin(seg.loc[seg.segment.isin(STATIONARY_BY_NATURE), "docdb_family_id"])
    return set(fam_text.loc[words | nature, "docdb_family_id"])
