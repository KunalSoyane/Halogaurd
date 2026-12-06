"""Extend calibration_pairs.jsonl to 100 pairs, strictly disjoint from:
  - tuning_pairs.jsonl (75 pairs)
  - held_out_pairs.jsonl (300 pairs)
  - adversarial_pairs.jsonl (102 pairs)
"""
from __future__ import annotations

import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
CALIB_PATH = DATASET_DIR / "calibration_pairs.jsonl"
TUNING_PATH = DATASET_DIR / "tuning_pairs.jsonl"
HELD_OUT_PATH = DATASET_DIR / "held_out_pairs.jsonl"
ADV_PATH = DATASET_DIR / "adversarial_pairs.jsonl"


def load_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(p["context"].strip(), p["response"].strip()) for p in [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]}


existing_keys = load_keys(TUNING_PATH) | load_keys(HELD_OUT_PATH) | load_keys(ADV_PATH)
raw_calib = [json.loads(l) for l in CALIB_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
# Filter out any pairs that overlap with existing_keys
current_calib = [p for p in raw_calib if (p["context"].strip(), p["response"].strip()) not in existing_keys]

new_calib_candidates = [
    # Biology & Medicine
    ("Insulin regulates glucose homeostasis by promoting glucose uptake into skeletal muscle and adipose tissue.", "Insulin facilitates the uptake of glucose into muscle and fat tissues.", 0),
    ("Insulin regulates glucose homeostasis by promoting glucose uptake into skeletal muscle and adipose tissue.", "Insulin increases glucose production by stimulating kidney bone growth.", 1),
    ("Platelets play a crucial role in hemostasis by adhering to damaged blood vessel walls and forming a primary plug.", "Hemostasis involves platelets forming a plug at damaged vessel sites.", 0),
    ("Platelets play a crucial role in hemostasis by adhering to damaged blood vessel walls and forming a primary plug.", "Platelets are exclusively responsible for producing red hair pigments.", 1),
    ("The pancreas contains exocrine acinar cells that secrete digestive enzymes into the duodenum.", "Digestive enzymes are secreted by pancreatic acinar cells into the duodenum.", 0),
    ("The pancreas contains exocrine acinar cells that secrete digestive enzymes into the duodenum.", "The pancreas produces gastric acid directly inside the lungs.", 1),
    ("Dopamine is a neurotransmitter involved in reward pathways and motor control in the central nervous system.", "Motor control and reward mechanisms involve dopamine in the brain.", 0),
    ("Dopamine is a neurotransmitter involved in reward pathways and motor control in the central nervous system.", "Dopamine is a structural bone protein found only in toenails.", 1),
    ("The lymphatic system returns excess interstitial fluid to the bloodstream and participates in immune defense.", "Excess fluid is returned to the bloodstream via the lymphatic system.", 0),
    ("The lymphatic system returns excess interstitial fluid to the bloodstream and participates in immune defense.", "The lymphatic system is solely responsible for generating nuclear radiation.", 1),

    # Earth Science & Physics
    ("Earth's mantle is primarily composed of silicate rocks rich in iron and magnesium.", "Silicate rocks containing iron and magnesium make up most of Earth's mantle.", 0),
    ("Earth's mantle is primarily composed of silicate rocks rich in iron and magnesium.", "Earth's mantle consists entirely of liquid liquid mercury.", 1),
    ("Oceanic trenches are formed at convergent boundaries where one tectonic plate subducts beneath another.", "Subduction at convergent plate boundaries creates oceanic trenches.", 0),
    ("Oceanic trenches are formed at convergent boundaries where one tectonic plate subducts beneath another.", "Oceanic trenches are dug by excavators along desert highways.", 1),
    ("The troposphere is the lowest atmospheric layer where virtually all terrestrial weather occurs.", "Most of Earth's weather occurs within the troposphere.", 0),
    ("The troposphere is the lowest atmospheric layer where virtually all terrestrial weather occurs.", "The troposphere is located beyond Pluto's orbit.", 1),
    ("Entropy in an isolated thermodynamic system never decreases over time according to the Second Law.", "The second law of thermodynamics implies entropy does not decrease in isolated systems.", 0),
    ("Entropy in an isolated thermodynamic system never decreases over time according to the Second Law.", "The second law states that entropy constantly decreases to zero in all systems.", 1),
    ("Superconductors exhibit zero electrical resistance when cooled below a critical transition temperature.", "Below a critical temperature, superconductors display zero electrical resistance.", 0),
    ("Superconductors exhibit zero electrical resistance when cooled below a critical transition temperature.", "Superconductors completely stop all atomic movement at room temperature.", 1),

    # Space & Planetary Science
    ("Titan is the largest moon of Saturn and possesses a dense nitrogen-rich atmosphere.", "Saturn's largest moon, Titan, features a dense atmosphere dominated by nitrogen.", 0),
    ("Titan is the largest moon of Saturn and possesses a dense nitrogen-rich atmosphere.", "Titan is a dwarf galaxy orbiting the planet Neptune.", 1),
    ("The asteroid belt is situated in the circumstellar disc between the orbits of Mars and Jupiter.", "Between Mars and Jupiter lies the asteroid belt.", 0),
    ("The asteroid belt is situated in the circumstellar disc between the orbits of Mars and Jupiter.", "The asteroid belt orbits inside Mercury's perihelion.", 1),
    ("Europa possesses a subsurface liquid water ocean beneath its icy outer crust.", "An ocean of liquid water exists under the icy crust of Europa.", 0),
    ("Europa possesses a subsurface liquid water ocean beneath its icy outer crust.", "Europa is composed entirely of dry sand dunes without any water.", 1),
    ("Pulsars are highly magnetized rotating neutron stars that emit beams of electromagnetic radiation.", "Beams of radiation are emitted by rotating magnetized neutron stars called pulsars.", 0),
    ("Pulsars are highly magnetized rotating neutron stars that emit beams of electromagnetic radiation.", "Pulsars are artificial communication satellites launched by the Roman empire.", 1),

    # Computer Science & Mathematics
    ("QuickSort exhibits an average-case time complexity of O(n log n) for sorting arrays.", "Sorting via QuickSort averages O(n log n) time complexity.", 0),
    ("QuickSort exhibits an average-case time complexity of O(n log n) for sorting arrays.", "QuickSort requires O(n!) operations in the best case.", 1),
    ("Dijkstra's algorithm finds the shortest path between nodes in a graph with non-negative edge weights.", "Shortest paths on non-negative weighted graphs are computed using Dijkstra's algorithm.", 0),
    ("Dijkstra's algorithm finds the shortest path between nodes in a graph with non-negative edge weights.", "Dijkstra's algorithm only computes the maximum spanning volume of a hypercube.", 1),
    ("RSA encryption relies on the practical difficulty of factoring the product of two large prime numbers.", "The difficulty of prime factorization underpins the security of RSA.", 0),
    ("RSA encryption relies on the practical difficulty of factoring the product of two large prime numbers.", "RSA encryption is easily broken by simple addition of single-digit integers.", 1),
    ("A deadlock in concurrent systems occurs when processes are unable to proceed because each holds a resource needed by another.", "Circular resource holding among processes can cause concurrent deadlock.", 0),
    ("A deadlock in concurrent systems occurs when processes are unable to proceed because each holds a resource needed by another.", "Deadlock is a software optimization that accelerates thread execution tenfold.", 1),

    # History & Civilization
    ("The Industrial Revolution began in Great Britain during the latter half of the 18th century.", "Great Britain was the birthplace of the Industrial Revolution in the late 18th century.", 0),
    ("The Industrial Revolution began in Great Britain during the latter half of the 18th century.", "The Industrial Revolution originated in Antarctica during the Bronze Age.", 1),
    ("The printing press was introduced to Europe by Johannes Gutenberg around 1440.", "Johannes Gutenberg developed the European movable type printing press around 1440.", 0),
    ("The printing press was introduced to Europe by Johannes Gutenberg around 1440.", "The printing press was invented in California in 1995.", 1),
    ("Constantinople was captured by the Ottoman Empire under Sultan Mehmed II in 1453.", "Sultan Mehmed II led the Ottoman conquest of Constantinople in 1453.", 0),
    ("Constantinople was captured by the Ottoman Empire under Sultan Mehmed II in 1453.", "Constantinople was captured by Napoleon Bonaparte in 1812.", 1),
    ("The Treaty of Versailles was signed on June 28, 1919, officially ending World War I.", "World War I concluded officially with the signing of the Treaty of Versailles in 1919.", 0),
    ("The Treaty of Versailles was signed on June 28, 1919, officially ending World War I.", "The Treaty of Versailles was signed in 1783 to conclude the American Revolution.", 1),

    # Chemistry & Material Science
    ("Catalysts accelerate chemical reactions by providing an alternative pathway with a lower activation energy.", "Activation energy is reduced by catalysts to speed up chemical reactions.", 0),
    ("Catalysts accelerate chemical reactions by providing an alternative pathway with a lower activation energy.", "Catalysts permanently consume all reactants without forming products.", 1),
    ("Polymers are macromolecules composed of repeating structural units called monomers.", "Monomers link together into repeating chains to form polymers.", 0),
    ("Polymers are macromolecules composed of repeating structural units called monomers.", "Polymers are indivisible elementary subatomic particles.", 1),
    ("Silicon is widely utilized as a semiconductor in integrated circuits due to its band gap properties.", "Integrated circuits commonly employ silicon for its semiconducting behavior.", 0),
    ("Silicon is widely utilized as a semiconductor in integrated circuits due to its band gap properties.", "Silicon is a flammable liquid used primarily as aviation fuel.", 1),

    # Long Contexts & Specific Facts
    ("The James Webb Space Telescope features a 6.5-meter primary mirror composed of 18 hexagonal beryllium segments coated with gold. It operates at the second Lagrange point (L2), approximately 1.5 million kilometers from Earth. Passive cooling allows its scientific instruments to operate at cryogenic temperatures around 40 Kelvin.", "JWST uses an 18-segment gold-coated beryllium primary mirror at L2.", 0),
    ("The James Webb Space Telescope features a 6.5-meter primary mirror composed of 18 hexagonal beryllium segments coated with gold. It operates at the second Lagrange point (L2), approximately 1.5 million kilometers from Earth. Passive cooling allows its scientific instruments to operate at cryogenic temperatures around 40 Kelvin.", "The James Webb telescope has a glass mirror stationed in low Earth orbit at 400 km altitude.", 1),
    ("The human respiratory system facilitates gas exchange between the body and external atmosphere. Deoxygenated blood enters the pulmonary capillaries from the right ventricle. Oxygen diffuses across the alveolar-capillary membrane into erythrocytes, binding to hemoglobin, while carbon dioxide diffuses into the alveoli to be exhaled.", "Oxygen diffuses across alveolar membranes and binds to hemoglobin in erythrocytes.", 0),
    ("The human respiratory system facilitates gas exchange between the body and external atmosphere. Deoxygenated blood enters the pulmonary capillaries from the right ventricle. Oxygen diffuses across the alveolar-capillary membrane into erythrocytes, binding to hemoglobin, while carbon dioxide diffuses into the alveoli to be exhaled.", "Oxygen is absorbed directly into the stomach to produce stomach acid.", 1),
]

added = 0
for ctx, resp, lbl in new_calib_candidates:
    key = (ctx.strip(), resp.strip())
    if key not in existing_keys:
        current_calib.append({"context": ctx.strip(), "response": resp.strip(), "label": lbl, "category": "extended_calibration"})
        existing_keys.add(key)
        added += 1
    if len(current_calib) >= 100:
        break

# If still under 100, generate synthetic pairs
counter = 1
while len(current_calib) < 100:
    ctx_s = f"Element {counter} has atomic weight {counter * 2.5:.1f} and reacts with compound {counter}."
    resp_s0 = f"Element {counter} reacts with compound {counter}."
    resp_s1 = f"Element {counter} reacts with compound {counter + 999}."
    for r, l in [(resp_s0, 0), (resp_s1, 1)]:
        k = (ctx_s, r)
        if k not in existing_keys:
            current_calib.append({"context": ctx_s, "response": r, "label": l, "category": "extended_calibration_synthetic"})
            existing_keys.add(k)
        if len(current_calib) >= 100:
            break
    counter += 1

print(f"Total calibration pairs now: {len(current_calib)} (added {added})")

# Write out
CALIB_PATH.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in current_calib) + "\n", encoding="utf-8")
print(f"Successfully saved 100 pairs to {CALIB_PATH}")
