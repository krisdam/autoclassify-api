"""
AutoClassify — Realistic Synthetic Auto Parts Dataset Generator (v2)
Generates ~10,000 auto parts WITH realistic noise:
  - Part-number-only entries (no descriptive text)
  - Stripped/minimal descriptions
  - Ambiguous parts that could be multiple categories
  - Abbreviations, jargon, typos
  - Supplier feed garbage (all-caps, weird formatting)
  - Cross-category confusion items
  
Target: Model accuracy ~85-92% (realistic for catalog classification)
"""

import csv
import random
import os

random.seed(42)

# ============================================================
# TAXONOMY
# ============================================================

TAXONOMY = {
    "Brakes": {
        "subs": ["Brake Pads", "Brake Rotors", "Brake Calipers", "Brake Lines", "Brake Fluid", "Drum Brakes", "Brake Hardware"],
        "keywords": ["ceramic", "semi-metallic", "organic", "vented", "drilled", "slotted", "DOT 3", "DOT 4", "anti-squeal", "low-dust", "friction"],
        "confusing_keywords": ["disc", "pad", "rotor", "caliper", "drum"],
    },
    "Batteries & Electrical": {
        "subs": ["Batteries", "Alternators", "Starters", "Ignition Coils", "Spark Plugs", "Fuses & Relays", "Wiring Harness"],
        "keywords": ["CCA", "AGM", "deep-cycle", "iridium", "platinum", "copper core", "amperage", "voltage", "12V", "terminal"],
        "confusing_keywords": ["plug", "wire", "coil", "starter", "battery"],
    },
    "Filters": {
        "subs": ["Oil Filters", "Air Filters", "Cabin Air Filters", "Fuel Filters", "Transmission Filters"],
        "keywords": ["filtration", "micron", "synthetic media", "cellulose", "high-flow", "HEPA", "activated carbon", "anti-drain back"],
        "confusing_keywords": ["filter", "element", "cartridge", "media"],
    },
    "Engine Parts": {
        "subs": ["Gaskets", "Timing Belts", "Pistons", "Camshafts", "Valve Covers", "Oil Pumps", "Engine Mounts"],
        "keywords": ["multi-layer steel", "MLS", "OHC", "DOHC", "interference", "hydraulic", "tensioner", "compression"],
        "confusing_keywords": ["gasket", "belt", "mount", "pump", "valve", "seal"],
    },
    "Suspension & Steering": {
        "subs": ["Shocks & Struts", "Control Arms", "Ball Joints", "Tie Rods", "Sway Bar Links", "Wheel Bearings"],
        "keywords": ["gas-charged", "monotube", "twin-tube", "pre-assembled", "sealed", "greaseable", "load-bearing", "ride height"],
        "confusing_keywords": ["arm", "joint", "link", "rod", "bearing"],
    },
    "Exhaust": {
        "subs": ["Mufflers", "Catalytic Converters", "Exhaust Pipes", "O2 Sensors", "Exhaust Manifolds", "Exhaust Gaskets"],
        "keywords": ["stainless steel", "aluminized", "upstream", "downstream", "wideband", "narrowband", "EPA compliant", "CARB"],
        "confusing_keywords": ["pipe", "sensor", "manifold", "converter"],
    },
    "Cooling System": {
        "subs": ["Radiators", "Water Pumps", "Thermostats", "Coolant Hoses", "Radiator Fans", "Coolant"],
        "keywords": ["aluminum core", "plastic tank", "serpentine", "impeller", "thermostat housing", "50/50 premixed", "full-strength", "antifreeze"],
        "confusing_keywords": ["pump", "hose", "fan", "coolant", "thermostat"],
    },
    "Transmission & Drivetrain": {
        "subs": ["Clutch Kits", "CV Joints", "Axle Shafts", "Transfer Cases", "Transmission Fluid", "Flywheels"],
        "keywords": ["automatic", "manual", "CVT", "ATF", "dual-mass", "pressure plate", "throw-out bearing", "spline", "boot kit"],
        "confusing_keywords": ["joint", "shaft", "bearing", "fluid", "kit"],
    },
    "Lighting": {
        "subs": ["Headlights", "Tail Lights", "Fog Lights", "Turn Signals", "LED Bulbs", "Light Assemblies"],
        "keywords": ["halogen", "LED", "HID", "xenon", "DOT/SAE", "driver side", "passenger side", "projector", "reflector", "lumen"],
        "confusing_keywords": ["bulb", "lamp", "assembly", "lens", "light"],
    },
    "Body & Trim": {
        "subs": ["Mirrors", "Door Handles", "Bumpers", "Fenders", "Grilles", "Windshield Wipers"],
        "keywords": ["power heated", "manual fold", "chrome", "painted", "primed", "OE style", "beam blade", "conventional", "all-season"],
        "confusing_keywords": ["handle", "mirror", "cover", "trim", "molding"],
    },
    "Fuel System": {
        "subs": ["Fuel Pumps", "Fuel Injectors", "Fuel Tanks", "Fuel Pressure Regulators", "Carburetor Parts"],
        "keywords": ["in-tank", "electric", "mechanical", "PSI", "flow rate", "port injection", "direct injection", "fuel rail"],
        "confusing_keywords": ["pump", "injector", "regulator", "rail", "tank"],
    },
    "HVAC & Climate": {
        "subs": ["Compressors", "Condensers", "Evaporators", "Blower Motors", "Heater Cores", "Expansion Valves"],
        "keywords": ["R-134a", "R-1234yf", "variable displacement", "fixed displacement", "parallel flow", "tube-and-fin", "CFM", "thermal"],
        "confusing_keywords": ["compressor", "motor", "valve", "core", "condenser"],
    },
    "Accessories & Hardware": {
        "subs": ["Floor Mats", "Cargo Liners", "Tow Hitches", "Roof Racks", "Fasteners", "Adhesives"],
        "keywords": ["all-weather", "custom-fit", "universal", "Class III", "Class IV", "cross bars", "stainless", "grade 8", "threadlocker"],
        "confusing_keywords": ["kit", "set", "hardware", "universal", "mount"],
    },
}

MULTI_LABEL_RULES = {
    "Brake Fluid": ["Brakes", "Accessories & Hardware"],
    "Wiring Harness": ["Batteries & Electrical", "Engine Parts"],
    "Coolant": ["Cooling System", "Accessories & Hardware"],
    "Transmission Fluid": ["Transmission & Drivetrain", "Accessories & Hardware"],
    "O2 Sensors": ["Exhaust", "Batteries & Electrical"],
    "Engine Mounts": ["Engine Parts", "Suspension & Steering"],
    "Exhaust Gaskets": ["Exhaust", "Engine Parts"],
    "Windshield Wipers": ["Body & Trim", "Accessories & Hardware"],
    "Heater Cores": ["HVAC & Climate", "Cooling System"],
    "Fuel Pressure Regulators": ["Fuel System", "Engine Parts"],
    "Ignition Coils": ["Batteries & Electrical", "Engine Parts"],
    "Timing Belts": ["Engine Parts", "Transmission & Drivetrain"],
    "Water Pumps": ["Cooling System", "Engine Parts"],
    "Wheel Bearings": ["Suspension & Steering", "Transmission & Drivetrain"],
    "Blower Motors": ["HVAC & Climate", "Batteries & Electrical"],
    "Oil Pumps": ["Engine Parts", "Fuel System"],
    "Radiator Fans": ["Cooling System", "Batteries & Electrical"],
}

BRANDS = [
    "ACDelco", "Bosch", "Denso", "Dorman", "Duralast", "Gates", "Moog", "Monroe",
    "Motorcraft", "NGK", "NAPA ProSelect", "Raybestos", "STP", "Valvoline", "Wagner",
    "WIX", "Champion", "Cardone", "Delphi", "Spectra Premium", "Standard Motor",
    "TRW", "Timken", "SKF", "Continental", "Dayco", "Aisin", "Beck/Arnley",
    "Four Seasons", "GPD", "Mahle", "Fel-Pro", "Victor Reinz", "Centric"
]

VEHICLES = [
    ("Toyota", "Camry"), ("Toyota", "Corolla"), ("Toyota", "RAV4"), ("Toyota", "Tacoma"),
    ("Honda", "Civic"), ("Honda", "Accord"), ("Honda", "CR-V"), ("Honda", "Pilot"),
    ("Ford", "F-150"), ("Ford", "Explorer"), ("Ford", "Escape"), ("Ford", "Mustang"),
    ("Chevrolet", "Silverado"), ("Chevrolet", "Equinox"), ("Chevrolet", "Malibu"),
    ("Nissan", "Altima"), ("Nissan", "Rogue"), ("Nissan", "Sentra"),
    ("Jeep", "Wrangler"), ("Jeep", "Grand Cherokee"),
    ("Ram", "1500"), ("Ram", "2500"),
    ("Hyundai", "Elantra"), ("Hyundai", "Tucson"), ("Hyundai", "Sonata"),
    ("Subaru", "Outback"), ("Subaru", "Forester"),
    ("BMW", "3 Series"), ("BMW", "X3"),
    ("Mercedes-Benz", "C-Class"), ("Audi", "A4"),
    ("Volkswagen", "Jetta"), ("Mazda", "CX-5"),
]

YEARS = list(range(2012, 2026))
ENGINES = ["2.0L", "2.4L", "2.5L", "3.0L V6", "3.5L V6", "3.6L V6",
           "5.0L V8", "5.3L V8", "5.7L V8", "6.2L V8", "2.0T", "3.5L EB",
           "1.5T", "2.7L EB", "1.8L", "2.0L TDI"]


# ============================================================
# NOISE FUNCTIONS — This is what makes the data realistic
# ============================================================

def add_typos(text):
    """Randomly introduce typos."""
    if random.random() > 0.3:
        return text
    words = text.split()
    if len(words) < 3:
        return text
    idx = random.randint(0, len(words) - 1)
    word = words[idx]
    if len(word) > 3:
        # Swap two adjacent chars
        pos = random.randint(1, len(word) - 2)
        word = word[:pos] + word[pos+1] + word[pos] + word[pos+2:]
        words[idx] = word
    return " ".join(words)


def abbreviate(text):
    """Replace common words with abbreviations."""
    abbrevs = {
        "assembly": "assy", "passenger": "pass", "driver": "drv",
        "replacement": "repl", "premium": "prem", "professional": "prof",
        "stainless steel": "SS", "aluminum": "alum", "automatic": "auto",
        "temperature": "temp", "performance": "perf", "complete": "comp",
        "includes": "incl", "hardware": "hdw", "mounting": "mtg",
        "front": "frt", "rear": "rr", "left": "LH", "right": "RH",
        "without": "w/o", "with": "w/", "number": "no.",
    }
    for full, abbr in abbrevs.items():
        if random.random() > 0.5:
            text = text.replace(full, abbr)
    return text


def strip_description(brand, sub, year, make, model):
    """Create a minimal/stripped description — simulates bad supplier data."""
    templates = [
        f"{brand} {sub}",
        f"{sub} - {make} {model}",
        f"{brand} #{random.randint(10000, 99999)}",
        f"{sub} {year} {make}",
        f"{brand} {sub[:sub.find(' ')] if ' ' in sub else sub}",
        f"{sub} ASSY {make}",
        f"{brand} OEM {sub}",
    ]
    return random.choice(templates)


def part_number_only(brand):
    """Generate a description that's just a part number — hardest to classify."""
    prefixes = ["", f"{brand} ", "OEM ", "Reman ", "NEW "]
    number_formats = [
        f"{random.randint(100, 999)}-{random.randint(1000, 9999)}",
        f"{chr(65+random.randint(0,25))}{chr(65+random.randint(0,25))}{random.randint(1000, 9999)}",
        f"{random.randint(10000, 99999)}{chr(65+random.randint(0,25))}",
        f"{brand[:3].upper()}{random.randint(100, 999)}-{random.randint(10, 99)}",
        f"P/N {random.randint(100000, 999999)}",
    ]
    return random.choice(prefixes) + random.choice(number_formats)


def supplier_feed_garbage(brand, sub, year, make, model, engine):
    """Simulate messy supplier feed data — ALL CAPS, bad formatting, extra fields."""
    templates = [
        f"{brand.upper()} {sub.upper()} {year} {make.upper()} {model.upper()} {engine} NEW IN BOX OEM QUALITY",
        f"*{sub}* -- {brand} -- FITS: {year}-{year+1} {make} {model} -- SHIPS FREE",
        f"{brand}|{sub}|{make}|{model}|{year}|{engine}|NEW",
        f"GENUINE {brand.upper()} {sub.upper()} FOR {make.upper()} {model.upper()} OE# {random.randint(10000,99999)}",
        f"{sub} ({brand}) [{year} {make} {model}] - Ref# {random.randint(1000,9999)}",
        f"NEW!! {brand} {sub} FIT {year} {make} {model} {engine} FAST SHIP QUALITY GUARANTEED",
    ]
    return random.choice(templates)


def cross_category_confuser(brand, sub, cat):
    """Create descriptions that use keywords from WRONG categories to confuse the model."""
    other_cats = [c for c in TAXONOMY.keys() if c != cat]
    wrong_cat = random.choice(other_cats)
    wrong_keywords = TAXONOMY[wrong_cat]["confusing_keywords"]
    wrong_kw = random.choice(wrong_keywords)

    templates = [
        f"{brand} {sub} with {wrong_kw} included. Complete kit.",
        f"{brand} {sub}. Also compatible as {wrong_kw} replacement.",
        f"{brand} {sub} - mounts near {wrong_kw} area. Hardware included.",
        f"Premium {sub} by {brand}. Related to {wrong_kw} system. Direct fit.",
        f"{brand} {sub} kit. Works with existing {wrong_kw} setup.",
    ]
    return random.choice(templates)


def vague_description(brand, sub):
    """Create intentionally vague descriptions."""
    templates = [
        f"{brand} automotive part. Professional quality.",
        f"Replacement {sub.split()[-1]} by {brand}. OE spec.",
        f"{brand} vehicle component. Direct fit replacement.",
        f"New {brand} part. See application guide for fitment.",
        f"{brand} - auto repair component. Quality guaranteed.",
        f"OEM replacement part by {brand}.",
        f"{brand} automotive. Professional grade.",
    ]
    return random.choice(templates)


# ============================================================
# GOOD DESCRIPTION TEMPLATES (for ~55% of data)
# ============================================================

GOOD_TEMPLATES = {
    "Brake Pads": [
        "{brand} {kw} brake pads for {year} {make} {model} {engine}. Low dust formula with chamfered edges. Includes hardware.",
        "{brand} premium {kw} front brake pad set for {year} {make} {model}. Consistent stopping power.",
        "Professional {kw} brake pads by {brand}. Direct fit {year} {make} {model}. Reduced noise and dust.",
    ],
    "Brake Rotors": [
        "{brand} {kw} disc brake rotor for {year} {make} {model}. Precision balanced, anti-rust coating.",
        "Premium {kw} brake rotor by {brand}. Optimal pad bedding surface. Fits {year} {make} {model}.",
    ],
    "Batteries": [
        "{brand} automotive battery, {kw} technology. {val1} CCA for {year} {make} {model}. 36-month warranty.",
        "{brand} {kw} car battery. Group size {val2}. Maintenance-free for {year} {make} {model}.",
    ],
    "Oil Filters": [
        "{brand} oil filter for {year} {make} {model} {engine}. {kw} media, 99% efficiency. Anti-drain back valve.",
        "{brand} premium {kw} oil filter. Direct OE replacement for {year} {make} {model}.",
    ],
    "Air Filters": [
        "{brand} engine air filter for {year} {make} {model} {engine}. {kw} panel design for maximum airflow.",
        "{brand} {kw} air filter element. Extended service life for {year} {make} {model}.",
    ],
    "Spark Plugs": [
        "{brand} {kw} spark plug for {year} {make} {model} {engine}. Fine-wire electrode, pre-gapped.",
        "{brand} {kw} tip spark plug for {year} {make} {model}. Superior ignition performance.",
    ],
    "Shocks & Struts": [
        "{brand} {kw} strut assembly for {year} {make} {model}. Complete with spring and mount. Ready to install.",
        "{brand} {kw} shock absorber, {year} {make} {model} rear. Improved handling and comfort.",
    ],
    "Radiators": [
        "{brand} {kw} radiator for {year} {make} {model} {engine}. With transmission cooler. Direct fit.",
        "{brand} cooling radiator, {kw} construction for {year} {make} {model}. Maximum cooling.",
    ],
    "Headlights": [
        "{brand} {kw} headlight assembly for {year} {make} {model}. DOT/SAE compliant. Clear lens.",
        "{brand} {kw} headlight bulb set for {year} {make} {model}. Enhanced visibility.",
    ],
    "Fuel Pumps": [
        "{brand} {kw} fuel pump module for {year} {make} {model} {engine}. Includes sending unit and strainer.",
        "{brand} {kw} fuel pump assembly. OE replacement for {year} {make} {model}.",
    ],
}

DEFAULT_GOOD_TEMPLATES = [
    "{brand} {sub} for {year} {make} {model} {engine}. {kw} construction. Professional grade. Direct OE replacement.",
    "{brand} premium {sub} for {year} {make} {model}. {kw} materials and engineering. Includes hardware.",
    "Professional {sub} by {brand}. Direct fit for {year} {make} {model} {engine}. {kw} design.",
    "{brand} OE replacement {sub} for {year} {make} {model}. {kw} specifications. Complete kit.",
]


def generate_good_description(brand, sub, year, make, model, engine, keywords):
    templates = GOOD_TEMPLATES.get(sub, DEFAULT_GOOD_TEMPLATES)
    template = random.choice(templates)
    kw = random.choice(keywords) if keywords else "premium"
    return template.format(
        brand=brand, sub=sub.lower(), year=year, make=make, model=model,
        engine=engine, kw=kw,
        val1=random.randint(500, 850),
        val2=random.choice([24, 35, 48, 51, 65, 75, 78]),
    )


# ============================================================
# DATASET GENERATION
# ============================================================

def generate_dataset(n=10000):
    parts = []
    categories = list(TAXONOMY.keys())

    # Distribution of description quality (this is what makes accuracy realistic)
    # ~55% good descriptions (model should get these right)
    # ~12% abbreviated/truncated (harder but doable)
    # ~10% supplier feed garbage (messy but classifiable)
    # ~8%  cross-category confusers (intentionally misleading)
    # ~7%  stripped/minimal descriptions (very little signal)
    # ~5%  vague descriptions (almost no category signal)
    # ~3%  part-number-only (impossible to classify from text alone)

    noise_distribution = [
        ("good", 0.55),
        ("abbreviated", 0.12),
        ("supplier_garbage", 0.10),
        ("cross_confuser", 0.08),
        ("stripped", 0.07),
        ("vague", 0.05),
        ("part_number_only", 0.03),
    ]

    for i in range(n):
        cat = random.choice(categories)
        sub = random.choice(TAXONOMY[cat]["subs"])
        keywords = TAXONOMY[cat]["keywords"]
        make, model = random.choice(VEHICLES)
        year = random.choice(YEARS)
        engine = random.choice(ENGINES)
        brand = random.choice(BRANDS)
        sku = f"NAP-{10000 + i}-{chr(65 + random.randint(0, 25))}{chr(65 + random.randint(0, 25))}"
        name = f"{brand} {sub}"

        # Pick noise type
        r = random.random()
        cumulative = 0
        noise_type = "good"
        for ntype, prob in noise_distribution:
            cumulative += prob
            if r <= cumulative:
                noise_type = ntype
                break

        # Generate description based on noise type
        if noise_type == "good":
            description = generate_good_description(brand, sub, year, make, model, engine, keywords)
        elif noise_type == "abbreviated":
            description = generate_good_description(brand, sub, year, make, model, engine, keywords)
            description = abbreviate(description)
            description = add_typos(description)
        elif noise_type == "supplier_garbage":
            description = supplier_feed_garbage(brand, sub, year, make, model, engine)
        elif noise_type == "cross_confuser":
            description = cross_category_confuser(brand, sub, cat)
        elif noise_type == "stripped":
            description = strip_description(brand, sub, year, make, model)
        elif noise_type == "vague":
            description = vague_description(brand, sub)
            # For vague descriptions, also mess up the name
            if random.random() > 0.5:
                name = f"{brand} Auto Part"
        elif noise_type == "part_number_only":
            description = part_number_only(brand)
            name = f"{brand} #{random.randint(10000, 99999)}"

        # Multi-label determination
        multi_labels = MULTI_LABEL_RULES.get(sub, [cat])
        is_multi_label = len(multi_labels) > 1
        secondary_category = ""
        if is_multi_label:
            secondary_category = [c for c in multi_labels if c != cat][0] if cat in multi_labels else multi_labels[1]

        parts.append({
            "sku": sku,
            "name": name,
            "brand": brand,
            "description": description,
            "vehicle": f"{year} {make} {model}",
            "engine": engine,
            "primary_category": cat,
            "sub_category": sub,
            "secondary_category": secondary_category,
            "is_multi_label": is_multi_label,
            "noise_type": noise_type,
        })

    return parts


def main():
    print("Generating 10,000 auto parts (with realistic noise)...")
    parts = generate_dataset(10000)

    output_path = os.path.join(os.path.dirname(__file__), "data", "auto_parts_10k.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=parts[0].keys())
        writer.writeheader()
        writer.writerows(parts)

    print(f"\nDataset saved to {output_path}")
    print(f"Total parts: {len(parts)}")
    print(f"Multi-label parts: {sum(1 for p in parts if p['is_multi_label'])}")

    # Noise distribution report
    from collections import Counter
    noise_counts = Counter(p["noise_type"] for p in parts)
    print(f"\nNoise distribution:")
    for ntype, count in sorted(noise_counts.items(), key=lambda x: -x[1]):
        print(f"  {ntype}: {count} ({count/len(parts)*100:.1f}%)")

    print(f"\nCategory distribution:")
    cat_counts = Counter(p["primary_category"] for p in parts)
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")

    # Show some noisy examples
    print(f"\n--- Sample Noisy Entries ---")
    for ntype in ["part_number_only", "vague", "stripped", "cross_confuser", "supplier_garbage"]:
        example = next(p for p in parts if p["noise_type"] == ntype)
        print(f"\n  [{ntype}] Category: {example['primary_category']}")
        print(f"  Name: {example['name']}")
        print(f"  Desc: {example['description']}")


if __name__ == "__main__":
    main()
