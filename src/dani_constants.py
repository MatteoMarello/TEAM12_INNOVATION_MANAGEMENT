# Extracted verbatim from step0_dani.ipynb (teammate code); constants and anchors only.
import re
CORE_MIN_SIM = 0.55
CORE_MIN_MARGIN = 0.00
MODEL_ID = "AI-Growth-Lab/PatentSBERTa"
MAX_SEQ_LENGTH = 256
SIMILARITY_GRID = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
MARGIN_GRID = [0.025, 0.050, 0.075, 0.100, 0.125, 0.150, 0.175]

# TIER 1: 7 CPC CORE (Y02E60/16 inclusa, ma ripulita da rumore meccanico/eolico F03D/B63/F16F/F16H)
CPC_CORE_STRICT = [
    "H02J15/",     # Sistemi per immagazzinare energia elettrica
    "F03B13/06",   # Centrali idroelettriche di pompaggio (PHES)
    "F02C6/16",    # Impianti ad aria compressa (CAES)
    "F03G3/094",   # Accumulo gravitazionale
    "H01M8/18",    # Batterie a flusso redox (VRFB, ecc.)
    "H01M10/39",   # Batterie ad alta temperatura (NaS / sali fusi)
]
CPC_CORE_SAFE = CPC_CORE_STRICT + ["Y02E60/16"]
MECHANICAL_NOISE_PREFIXES = ("F03D", "B63", "F16F", "F16H")

# TIER 2A: CPC dirette ma eterogenee/ambigue -> valutate dalla grid search del modello
CPC_DIRECT_SEMANTIC = [
    "H02J3/28", "H02J3/30", "H02J3/32",
    "H02J1/16", "H02J13/183",
    "Y02E60/14", "Y02E70/30",
    "F28D20/", "F01K3/", "H02K7/025",
]

CPC_DIRECT = CPC_CORE_SAFE + CPC_DIRECT_SEMANTIC

# TIER 2B: CPC ampie invariate (mantengono il retrieval completo da ~16k famiglie)
CPC_BROAD_STORAGE = [
    "H01G11/", "H01M10/", "Y02E60/10", "Y02E60/13",
    "H02J7/", "H02M", "F03G3/", "Y02E60/32",
]

CPC_GRID_CONTEXT = [
    "H02J3/", "H02J1/", "H02J13/", "H02J2300/",
    "Y02E10/", "Y02E70/30", "Y02E40/70", "Y04S10/",
]

CPC_EV_GRID = ("H02J3/322",)
CPC_EXCLUDE_PREFIXES = ("B60", "B61", "B64", "F21", "Y02T", "Y02B")

# Verifica testuale per il Tier 1 CORE
CORE_STORAGE_TEXT_RE = re.compile(
    r"\b(?:energy\s+stor|power\s+stor|electric(?:ity|al)?\s+stor|"
    r"pumped[- ]?(?:hydro|storage)|compressed[- ]?air|liquid[- ]?air|"
    r"flywheel|gravit(?:y|ational)|flow\s+batter|redox\s+flow|"
    r"molten\s+salt|carnot\s+battery|superconducting\s+magnetic|\bsmes\b|bess)\b",
    flags=re.IGNORECASE,
)

# Prerequisito lessicale per il Tier 2: elimina puri inverter/turbine privi di qualsiasi riferimento allo storage
STORAGE_PRESENCE_RE = re.compile(
    r"\b(?:energy[- ]stor\w*|power[- ]stor\w*|electric(?:ity|al)?[- ]stor\w*|"
    r"stor(?:e|es|ing|ed)\s+(?:electric\w*|energy|power|heat|thermal|compressed|water|hydrogen)|"
    r"batter(?:y|ies)|bess|accumulator|pumped[- ]?(?:hydro|storage)|"
    r"compressed[- ]?air|liquid[- ]?air|cryogenic\s+energy|flywheel|"
    r"gravit(?:y|ational)\s+(?:energy\s+)?stor\w*|thermal\s+(?:energy\s+)?stor\w*|"
    r"heat[- ]?stor\w*|molten[- ]?salt|carnot\s+battery|supercapacitor|ultracapacitor|"
    r"superconducting\s+magnetic|\bsmes\b|flow\s+batter\w*|redox\s+flow)\b",
    flags=re.IGNORECASE,
)

SECTOR_KEYWORDS = [
    "utility-scale", "utility scale", "grid-scale", "grid scale",
    "grid-connected energy storage", "stationary energy storage",
    "battery energy storage system", "energy storage power station",
    "energy storage station", "offshore energy storage",
    "subsea energy storage", "underwater energy storage",
    "hydro-pneumatic energy storage", "pumped hydro",
    "pumped storage power", "pumped-storage power",
    "compressed air energy storage", "compressed-air energy storage",
    "liquid air energy storage", "carbon dioxide energy storage",
    "pumped thermal energy storage", "carnot battery",
    "redox flow battery", "vanadium flow battery",
    "molten salt thermal storage", "molten salt energy storage",
    "flywheel energy storage", "gravity energy storage",
    "gravitational energy storage", "superconducting magnetic energy storage",
    "power-to-power", "grid energy storage", "electricity storage",
    "long duration energy storage", "long-duration energy storage",
]

COMPUTER_STORAGE_BOILERPLATE = re.compile(
    r"\b(?:non[- ]?transitory\s+)?(?:computer|machine|processor)[- ]?readable\s+storage\s+medi(?:um|a)\b"
    r"|\bstorage\s+medi(?:um|a)\b",
    flags=re.IGNORECASE,
)

DOMAIN_EXCLUSION = re.compile(
    r"\b(?:micro[- ]?grids?|off[- ]?grid|islanded\s+(?:grid|network))\b"
    r"|\b(?:uninterruptible\s+power\s+suppl(?:y|ies)|UPS)\b"
    r"|\b(?:electric|hybrid|motor|autonomous)\s+vehicles?\b"
    r"|\b(?:traction\s+batter(?:y|ies)|vehicle[- ]mounted|on[- ]board\s+vehicle)\b"
    r"|\b(?:ev\s+charging|charging\s+piles?|battery\s+swapping|vehicle[- ]to[- ]grid|V2G)\b"
    r"|\b(?:household|home\s+energy\s+management|HEMS|behind[- ]the[- ]meter)\b"
    r"|\b(?:rooftop|residential\s+(?:battery|energy\s+storage|pv|photovoltaic))\b"
    r"|\b(?:portable\s+(?:power|battery|energy)|street\s+lamps?|motor\s+homes?)\b"
    r"|\b(?:domestic\s+hot[- ]?water|solar\s+water\s+heater|space\s+heating|greenhouse\s+heating)\b"
    r"|\b(?:emergency\s+pitch|blade\s+de[- ]?icing)\b",
    flags=re.IGNORECASE,
)


ANCHORS_PHYSICAL_PLANT = [
    "A grid-connected battery energy storage power station comprises modular battery racks, containerized enclosures, and power conversion equipment to store and discharge electricity to a utility network.",
    "A stationary redox flow battery power plant uses external electrolyte storage tanks, electrochemical cell stacks, and circulation pumps to deliver long-duration electricity storage to a power grid.",
    "A stationary high-temperature or long-duration battery installation employs sodium-sulfur, metal-halide, or iron-air modules connected to a substation for dispatchable grid electricity.",
    "A pumped hydroelectric storage power plant pumps water from a lower reservoir to an upper or submerged offshore reservoir during charging and drives a hydraulic turbine generator during discharge.",
    "A compressed air energy storage power station compresses air into an underground cavern or pressure tank using surplus electricity and expands it through a turbine generator for the power grid.",
    "A liquid air or compressed carbon dioxide cryogenic energy storage plant liquefies a working gas using electrical power, stores it in insulated tanks, and expands it through a turbine to generate electricity.",
    "A gravitational energy storage facility lifts heavy solid masses or weighted blocks using electric motors to store potential energy and lowers them to drive electric generators feeding the grid.",
    "A stationary flywheel energy storage station couples high-speed rotating flywheels with motor-generator units connected to an electric power network for rapid frequency stabilization.",
    "A stationary electrical storage plant connects superconducting magnetic energy storage coils or utility supercapacitor banks to a transmission or distribution bus for grid power support.",
    "A pumped thermal energy storage or Carnot battery power plant converts surplus grid electricity into high-temperature stored heat and drives a heat engine or steam turbine to regenerate electricity.",
    "A concentrated solar thermal power station stores heat in molten salt or solid thermal storage tanks and discharges steam to a turbine generator for delayed electricity delivery to the utility grid.",
    "A reversible power-to-hydrogen-to-power storage plant produces hydrogen via water electrolysis, stores it in bulk tanks or caverns, and reconverts it into grid electricity via fuel cells or turbines.",
    "A hybrid utility power station integrates a wind farm or solar photovoltaic plant with a co-located stationary energy storage facility to absorb curtailed generation and dispatch electricity to the grid.",
]

ANCHORS_GRID_SOFTWARE = [
    "A control method for a grid-connected battery energy storage system schedules charging and discharging power according to state of charge, load demand, and transmission network constraints.",
    "An optimal day-ahead and real-time dispatch algorithm operates a utility-scale energy storage station for peak shaving, valley filling, and electricity market arbitrage on a power grid.",
    "A siting and sizing optimization method determines the rated power and energy capacity of grid-side or renewable-coupled energy storage stations to minimize system operating and curtailment costs.",
    "A frequency regulation control strategy coordinates a battery or flywheel energy storage plant with generators to supply automatic generation control, primary frequency response, and virtual inertia.",
    "A grid-forming inverter and power conversion controller regulates bidirectional active power, reactive power, bus voltage, and fault ride-through of a stationary battery energy storage station.",
    "A centralized supervisory control platform aggregates distributed stationary battery storage stations into a coordinated virtual power plant fleet providing balancing power and ancillary services to the grid.",
    "A coordinated wind-storage or solar-storage power smoothing controller filters renewable power fluctuations and computes charge and discharge references for a co-located energy storage plant.",
    "A plant-level battery monitoring and safety system tracks state of charge, state of health, degradation, and thermal runaway protection across multiple battery containers in an energy storage station.",
]

# Ancore negative senza collisioni lessicali con le positive
ANCHORS_OUT_OF_SCOPE = [
    "A wind turbine generator and rotor pitch controller optimize aerodynamic torque and blade speed to feed wind electricity directly into a power line.",
    "A photovoltaic solar panel array and maximum power point tracking inverter convert sunlight direct current into alternating current for a power feeder.",
    "A multiport DC-DC converter circuit, semiconductor switching bridge, rectifier topology, or harmonic filter improves electronic power supply efficiency at circuit level.",
    "A lithium-ion battery cell invention improves cathode active material synthesis, solid electrolyte composition, separator film coating, or electrode fabrication.",
    "An internal battery pack equalization circuit measures single-cell voltage and balances individual cells inside a portable battery pack or consumer electronics module.",
    "An electric vehicle charging pile, battery swapping cabinet, or traction motor drive charges and powers an electric automobile or railway locomotive.",
    "A residential rooftop solar installation and home energy management controller schedule household appliances and a domestic wall battery to reduce building electricity bills.",
    "An isolated off-grid microgrid, telecom station reserve battery, or uninterruptible power supply provides emergency backup power during local outages.",
    "A building air conditioning heat pump, domestic hot water boiler, greenhouse heater, or district heating accumulator stores heat for indoor climate control.",
    "An industrial chemical water electrolyzer reactor and gas purification membrane manufacture hydrogen feedstock for ammonia synthesis or petroleum refining.",
    "A hydraulic piston accumulator, pneumatic actuator, or mechanical clutch flywheel transfers kinetic force in construction machinery and industrial equipment.",
    "A seawater desalination membrane plant, wastewater treatment reactor, or geological carbon dioxide sequestration well purifies water or injects flue gas underground.",
]

