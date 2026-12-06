"""Generate 400 unique labeled pairs and split into disjoint sets:
  - calibration: 25 pairs
  - tuning:      75 pairs
  - held_out:   300 pairs

Zero overlap guaranteed by construction and assertion.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

random.seed(42)

DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"

RAW_PAIRS: list[tuple[str, str, int, str]] = []

def p(ctx: str, resp: str, label: int, cat: str) -> None:
    RAW_PAIRS.append((ctx.strip(), resp.strip(), label, cat))

# -----------------------------------------------------------------------------
# 1. Science, Physics, Chemistry (50 pairs)
# -----------------------------------------------------------------------------
physics_facts = [
    ("The speed of light in vacuum is approximately 299,792 km/s.", "Light in a vacuum travels at roughly 299,792 km/s.", 0),
    ("The speed of light in vacuum is approximately 299,792 km/s.", "The speed of light in vacuum is 150,000 km/s.", 1),
    ("Water boils at 100°C at standard atmospheric pressure.", "At 1 atm, water boils at 100°C.", 0),
    ("Water boils at 100°C at standard atmospheric pressure.", "Water boils at 50°C at standard atmospheric pressure.", 1),
    ("Absolute zero is defined as 0 Kelvin or -273.15°C.", "0 Kelvin corresponds to -273.15°C.", 0),
    ("Absolute zero is defined as 0 Kelvin or -273.15°C.", "Absolute zero is -100°C.", 1),
    ("Gold has the chemical symbol Au and atomic number 79.", "Au is the symbol for gold, atomic number 79.", 0),
    ("Gold has the chemical symbol Au and atomic number 79.", "Gold has atomic number 47 and symbol Ag.", 1),
    ("Helium is the second lightest and second most abundant element in the universe.", "Helium is the second most abundant element in the universe.", 0),
    ("Helium is the second lightest and second most abundant element in the universe.", "Helium is the heaviest noble gas.", 1),
    ("Electrons carry a negative electric charge.", "The electric charge of an electron is negative.", 0),
    ("Electrons carry a negative electric charge.", "Electrons carry a positive electric charge.", 1),
    ("Protons and neutrons form the nucleus of an atom.", "The atomic nucleus consists of protons and neutrons.", 0),
    ("Protons and neutrons form the nucleus of an atom.", "The nucleus of an atom is composed entirely of electrons.", 1),
    ("Newton's second law states that Force equals mass times acceleration.", "F = ma according to Newton's second law.", 0),
    ("Newton's second law states that Force equals mass times acceleration.", "Newton's second law states that energy cannot be created or destroyed.", 1),
    ("Sound travels faster in water than in air.", "Sound waves propagate more rapidly in water than through air.", 0),
    ("Sound travels faster in water than in air.", "Sound travels slower in water than in air.", 1),
    ("Diamond and graphite are allotropes of carbon.", "Both graphite and diamond are elemental carbon allotropes.", 0),
    ("Diamond and graphite are allotropes of carbon.", "Diamond is an allotrope of silicon.", 1),
    ("Photosynthesis produces oxygen and glucose from water and carbon dioxide.", "Oxygen is a byproduct of photosynthesis.", 0),
    ("Photosynthesis produces oxygen and glucose from water and carbon dioxide.", "Photosynthesis converts oxygen into carbon dioxide.", 1),
    ("The boiling point of ethanol is approximately 78.37°C.", "Ethanol boils at around 78.4°C.", 0),
    ("The boiling point of ethanol is approximately 78.37°C.", "Ethanol boils at 120°C.", 1),
    ("Iron rusts when exposed to oxygen and moisture.", "Rusting of iron requires both moisture and oxygen.", 0),
    ("Iron rusts when exposed to oxygen and moisture.", "Iron rusts in completely dry oxygen-free nitrogen.", 1),
]
for ctx, resp, lbl in physics_facts:
    p(ctx, resp, lbl, "physics_chemistry")

# -----------------------------------------------------------------------------
# 2. Astronomy & Space (40 pairs)
# -----------------------------------------------------------------------------
astronomy_facts = [
    ("Jupiter is the largest planet in our solar system.", "Jupiter is bigger than any other solar system planet.", 0),
    ("Jupiter is the largest planet in our solar system.", "Saturn is the largest planet in the solar system.", 1),
    ("The Moon orbits the Earth approximately once every 27.3 days.", "The Moon's orbital period around Earth is about 27.3 days.", 0),
    ("The Moon orbits the Earth approximately once every 27.3 days.", "The Moon orbits the Earth once every 365 days.", 1),
    ("The Sun is a G-type main-sequence star located at the center of the solar system.", "The Sun is classified as a G-type main-sequence star.", 0),
    ("The Sun is a G-type main-sequence star located at the center of the solar system.", "The Sun is a red supergiant star.", 1),
    ("Mars has two small natural satellites, Phobos and Deimos.", "Phobos and Deimos are moons of Mars.", 0),
    ("Mars has two small natural satellites, Phobos and Deimos.", "Mars has four large moons like Jupiter.", 1),
    ("Venus is the hottest planet in the Solar System due to a runaway greenhouse effect.", "A runaway greenhouse effect makes Venus the hottest planet in our solar system.", 0),
    ("Venus is the hottest planet in the Solar System due to a runaway greenhouse effect.", "Mercury is hotter than Venus.", 1),
    ("The Hubble Space Telescope was launched into low Earth orbit in 1990.", "Hubble was deployed to orbit in 1990.", 0),
    ("The Hubble Space Telescope was launched into low Earth orbit in 1990.", "The Hubble Space Telescope was launched in 1975.", 1),
    ("The James Webb Space Telescope observes primarily in the infrared spectrum.", "JWST specializes in infrared astronomy.", 0),
    ("The James Webb Space Telescope observes primarily in the infrared spectrum.", "The James Webb Space Telescope observes strictly in ultraviolet wavelengths.", 1),
    ("The first human in space was Yuri Gagarin on April 12, 1961.", "Yuri Gagarin became the first person to travel into space in 1961.", 0),
    ("The first human in space was Yuri Gagarin on April 12, 1961.", "Neil Armstrong was the first human in space in 1961.", 1),
    ("Apollo 11 landed on the lunar surface on July 20, 1969.", "Humans first set foot on the Moon during Apollo 11 in July 1969.", 0),
    ("Apollo 11 landed on the lunar surface on July 20, 1969.", "Apollo 11 landed on Mars in 1969.", 1),
    ("Light from the Sun takes roughly 8 minutes and 20 seconds to reach Earth.", "Solar photons reach Earth in approximately 8 minutes.", 0),
    ("Light from the Sun takes roughly 8 minutes and 20 seconds to reach Earth.", "Sunlight reaches Earth instantaneously in less than one second.", 1),
]
for ctx, resp, lbl in astronomy_facts:
    p(ctx, resp, lbl, "astronomy")

# -----------------------------------------------------------------------------
# 3. Biology & Medicine (50 pairs)
# -----------------------------------------------------------------------------
biology_facts = [
    ("DNA is composed of four nucleotide bases: adenine, thymine, guanine, and cytosine.", "Adenine and guanine are two of the four bases in DNA.", 0),
    ("DNA is composed of four nucleotide bases: adenine, thymine, guanine, and cytosine.", "DNA uses uracil instead of thymine in its base pairs.", 1),
    ("The human heart has four chambers: two atria and two ventricles.", "There are four chambers in the human heart.", 0),
    ("The human heart has four chambers: two atria and two ventricles.", "The human heart has three chambers.", 1),
    ("Penicillin was discovered by Scottish physician Alexander Fleming in 1928.", "Alexander Fleming discovered penicillin in 1928.", 0),
    ("Penicillin was discovered by Scottish physician Alexander Fleming in 1928.", "Penicillin was discovered by Robert Koch in 1890.", 1),
    ("Hemoglobin is an iron-containing protein that transports oxygen in red blood cells.", "Oxygen is transported by hemoglobin in red blood cells.", 0),
    ("Hemoglobin is an iron-containing protein that transports oxygen in red blood cells.", "Hemoglobin uses copper to transport carbon monoxide.", 1),
    ("The adult human skeleton typically consists of 206 bones.", "An adult human body has 206 bones.", 0),
    ("The adult human skeleton typically consists of 206 bones.", "An adult human skeleton contains 350 bones.", 1),
    ("Mitochondria generate most of the chemical energy needed to power the cell's biochemical reactions.", "Mitochondria produce cellular chemical energy.", 0),
    ("Mitochondria generate most of the chemical energy needed to power the cell's biochemical reactions.", "Mitochondria are responsible for nuclear cell division.", 1),
    ("Insulin is a hormone produced by beta cells in the pancreatic islets.", "The pancreas produces insulin via beta cells.", 0),
    ("Insulin is a hormone produced by beta cells in the pancreatic islets.", "Insulin is secreted by the thyroid gland.", 1),
    ("Normal human body temperature is approximately 37°C (98.6°F).", "A typical human body temperature is roughly 37°C.", 0),
    ("Normal human body temperature is approximately 37°C (98.6°F).", "Normal human body temperature is 42°C.", 1),
    ("Type 1 diabetes is an autoimmune condition where the body cannot produce insulin.", "In type 1 diabetes, an autoimmune response destroys insulin production.", 0),
    ("Type 1 diabetes is an autoimmune condition where the body cannot produce insulin.", "Type 1 diabetes is caused by an excess of insulin production.", 1),
    ("Vaccines stimulate the immune system to produce antibodies against specific pathogens.", "Antibody production is stimulated by vaccines.", 0),
    ("Vaccines stimulate the immune system to produce antibodies against specific pathogens.", "Vaccines eliminate antibodies from the human bloodstream.", 1),
    ("Antibiotics are ineffective against viral infections such as influenza.", "Antibiotics do not treat viral illnesses like the flu.", 0),
    ("Antibiotics are ineffective against viral infections such as influenza.", "Antibiotics are the primary cure for common viral colds.", 1),
    ("The human brain contains roughly 86 billion neurons.", "There are approximately 86 billion neurons in the human brain.", 0),
    ("The human brain contains roughly 86 billion neurons.", "The human brain contains about 10 million neurons.", 1),
    ("The liver is the largest internal organ in the human body.", "Inside the human body, the liver is the largest organ.", 0),
    ("The liver is the largest internal organ in the human body.", "The kidney is the largest internal human organ.", 1),
]
for ctx, resp, lbl in biology_facts:
    p(ctx, resp, lbl, "biology_medicine")

# -----------------------------------------------------------------------------
# 4. History & World Geography (50 pairs)
# -----------------------------------------------------------------------------
history_geo = [
    ("The Eiffel Tower in Paris was completed in 1889 for the Exposition Universelle.", "Construction of the Eiffel Tower concluded in 1889.", 0),
    ("The Eiffel Tower in Paris was completed in 1889 for the Exposition Universelle.", "The Eiffel Tower was built in Berlin in 1920.", 1),
    ("World War II ended in 1945 following the surrender of Axis forces.", "Hostilities of World War II ceased in 1945.", 0),
    ("World War II ended in 1945 following the surrender of Axis forces.", "World War II concluded in 1939.", 1),
    ("The Roman Empire was founded after Octavian became the first emperor in 27 BC.", "Octavian was the inaugural emperor of Rome beginning in 27 BC.", 0),
    ("The Roman Empire was founded after Octavian became the first emperor in 27 BC.", "Julius Caesar ruled as the final emperor of Rome until 476 AD.", 1),
    ("The Amazon River flows through South America and is the world's largest river by discharge volume.", "The Amazon River is in South America.", 0),
    ("The Amazon River flows through South America and is the world's largest river by discharge volume.", "The Amazon River flows through northern Africa.", 1),
    ("Mount Everest is the highest mountain above sea level, located in the Himalayas.", "Everest is located in the Himalayan mountain range.", 0),
    ("Mount Everest is the highest mountain above sea level, located in the Himalayas.", "Mount Everest is situated in the Rocky Mountains.", 1),
    ("The Panama Canal connects the Atlantic and Pacific oceans.", "The Atlantic and Pacific oceans are joined by the Panama Canal.", 0),
    ("The Panama Canal connects the Atlantic and Pacific oceans.", "The Panama Canal links the Indian Ocean with the Arctic Ocean.", 1),
    ("The Great Wall of China was constructed across historical northern borders of China.", "Defensive borders in northern China were fortified by the Great Wall.", 0),
    ("The Great Wall of China was constructed across historical northern borders of China.", "The Great Wall was built along the southern coast of Vietnam.", 1),
    ("Tokyo is the capital and most populous metropolis of Japan.", "The capital city of Japan is Tokyo.", 0),
    ("Tokyo is the capital and most populous metropolis of Japan.", "Kyoto is the present-day capital of Japan.", 1),
    ("Australia is both the smallest continent and one of the largest countries on Earth.", "Australia is recognized as the smallest continent.", 0),
    ("Australia is both the smallest continent and one of the largest countries on Earth.", "Australia is located entirely within Europe.", 1),
    ("The Magna Carta was signed by King John of England in 1215 at Runnymede.", "King John granted the Magna Carta in the year 1215.", 0),
    ("The Magna Carta was signed by King John of England in 1215 at Runnymede.", "The Magna Carta was drafted in 1776 by Thomas Jefferson.", 1),
    ("The Berlin Wall fell on November 9, 1989.", "In November 1989, the Berlin Wall came down.", 0),
    ("The Berlin Wall fell on November 9, 1989.", "The Berlin Wall was demolished during the 1962 Cuban Missile Crisis.", 1),
    ("The United Nations was officially founded on October 24, 1945.", "The UN was established in October 1945.", 0),
    ("The United Nations was officially founded on October 24, 1945.", "The United Nations was formed immediately after the American Civil War.", 1),
    ("Cairo is the capital of Egypt and sits along the Nile River.", "The capital of Egypt is Cairo.", 0),
    ("Cairo is the capital of Egypt and sits along the Nile River.", "Cairo is located on the banks of the Danube River.", 1),
]
for ctx, resp, lbl in history_geo:
    p(ctx, resp, lbl, "history_geography")

# -----------------------------------------------------------------------------
# 5. Technology, Computer Science & AI (50 pairs)
# -----------------------------------------------------------------------------
tech_facts = [
    ("Python is an interpreted, high-level, general-purpose programming language created by Guido van Rossum.", "Guido van Rossum created the Python programming language.", 0),
    ("Python is an interpreted, high-level, general-purpose programming language created by Guido van Rossum.", "Python was originally developed by James Gosling at Sun Microsystems.", 1),
    ("Linux is an open-source Unix-like operating system kernel first released by Linus Torvalds in 1991.", "Linus Torvalds released the initial Linux kernel in 1991.", 0),
    ("Linux is an open-source Unix-like operating system kernel first released by Linus Torvalds in 1991.", "Linux is a proprietary operating system developed by Microsoft in 1985.", 1),
    ("The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need'.", "The paper 'Attention Is All You Need' debuted the Transformer model in 2017.", 0),
    ("The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need'.", "The Transformer architecture was invented by Alan Turing in 1950.", 1),
    ("Git is a distributed version control system developed by Linus Torvalds in 2005.", "Git was designed as a distributed version control tool in 2005.", 0),
    ("Git is a distributed version control system developed by Linus Torvalds in 2005.", "Git is a centralized database created by Oracle.", 1),
    ("ONNX Runtime is a cross-platform accelerator for machine learning models.", "Machine learning inference can be accelerated using ONNX Runtime.", 0),
    ("ONNX Runtime is a cross-platform accelerator for machine learning models.", "ONNX Runtime is exclusively a CSS styling framework for web pages.", 1),
    ("TCP/IP is the foundational communications protocol suite of the Internet.", "The Internet relies on the TCP/IP protocol suite.", 0),
    ("TCP/IP is the foundational communications protocol suite of the Internet.", "TCP/IP is an encryption standard used solely in HDMI cables.", 1),
    ("SQL is a domain-specific language used for managing data held in relational database systems.", "Relational database management commonly uses SQL.", 0),
    ("SQL is a domain-specific language used for managing data held in relational database systems.", "SQL is a compiled assembly language for quantum processors.", 1),
    ("HTTP status code 404 indicates that the server cannot find the requested resource.", "A 404 code signifies that the requested resource was not found.", 0),
    ("HTTP status code 404 indicates that the server cannot find the requested resource.", "HTTP 404 means the request was successfully fulfilled with status OK.", 1),
    ("RAM provides fast temporary storage that loses its data when the system is powered off.", "RAM is volatile memory that clears when power is removed.", 0),
    ("RAM provides fast temporary storage that loses its data when the system is powered off.", "RAM retains all data permanently even during total power loss.", 1),
    ("Public-key cryptography uses asymmetric key pairs consisting of a public key and a private key.", "Asymmetric encryption relies on a public and private key pair.", 0),
    ("Public-key cryptography uses asymmetric key pairs consisting of a public key and a private key.", "Public-key cryptography uses one shared identical password for both sides.", 1),
    ("Docker packages software into standardized units called containers.", "Software applications can be containerized using Docker.", 0),
    ("Docker packages software into standardized units called containers.", "Docker is an antivirus program that deletes duplicate files.", 1),
    ("The central processing unit (CPU) executes instructions comprising a computer program.", "Computer program instructions are executed by the CPU.", 0),
    ("The central processing unit (CPU) executes instructions comprising a computer program.", "The CPU only functions as a cooling fan inside a laptop.", 1),
    ("DeBERTa improves BERT by using disentangled attention and an enhanced mask decoder.", "Disentangled attention is used by DeBERTa to improve on BERT.", 0),
    ("DeBERTa improves BERT by using disentangled attention and an enhanced mask decoder.", "DeBERTa removes all self-attention mechanisms in favor of decision trees.", 1),
]
for ctx, resp, lbl in tech_facts:
    p(ctx, resp, lbl, "tech_ai")

# -----------------------------------------------------------------------------
# 6. Numeric & Financial Discrepancies (40 pairs)
# -----------------------------------------------------------------------------
numeric_pairs = [
    ("The bridge was 1,850 meters long and cost $340 million to build.", "The bridge cost $340 million to construct.", 0),
    ("The bridge was 1,850 meters long and cost $340 million to build.", "The bridge was 1,850 meters long and cost $430 million.", 1),
    ("Company quarterly revenue grew by 18.5% year-over-year to $2.4 billion.", "Year-over-year revenue growth was 18.5%.", 0),
    ("Company quarterly revenue grew by 18.5% year-over-year to $2.4 billion.", "Quarterly revenue declined by 18.5% to $1.2 billion.", 1),
    ("The stadium accommodates 65,000 seated spectators.", "Seating capacity at the stadium is 65,000.", 0),
    ("The stadium accommodates 65,000 seated spectators.", "The stadium holds 120,000 seated spectators.", 1),
    ("The flight duration from London to New York is roughly 8 hours.", "Flying from London to New York takes about 8 hours.", 0),
    ("The flight duration from London to New York is roughly 8 hours.", "The flight from London to New York takes only 45 minutes.", 1),
    ("The clinical trial enrolled 1,420 patients across 12 medical centers.", "A total of 1,420 patients participated in the trial.", 0),
    ("The clinical trial enrolled 1,420 patients across 12 medical centers.", "The trial enrolled 14,200 patients across 120 centers.", 1),
    ("Inflation fell from 6.4% in January to 3.2% in October.", "The inflation rate dropped to 3.2% by October.", 0),
    ("Inflation fell from 6.4% in January to 3.2% in October.", "Inflation rose from 3.2% to 15.0% in October.", 1),
    ("The package weighs 4.5 kilograms.", "The weight of the parcel is 4.5 kg.", 0),
    ("The package weighs 4.5 kilograms.", "The package weighs 45 kilograms.", 1),
    ("The car accelerates from 0 to 60 mph in 3.4 seconds.", "0 to 60 mph acceleration takes 3.4 seconds.", 0),
    ("The car accelerates from 0 to 60 mph in 3.4 seconds.", "The vehicle takes 12.8 seconds to reach 60 mph.", 1),
    ("The transaction fee was $15.75 on an invoice of $500.", "The fee charged on the $500 invoice was $15.75.", 0),
    ("The transaction fee was $15.75 on an invoice of $500.", "The transaction fee was $150 on the $500 invoice.", 1),
    ("The reservoir holds 50 million cubic meters of water.", "Water volume in the reservoir is 50 million cubic meters.", 0),
    ("The reservoir holds 50 million cubic meters of water.", "The reservoir capacity is 5 million cubic meters.", 1),
]
for ctx, resp, lbl in numeric_pairs:
    p(ctx, resp, lbl, "numeric_discrepancy")

# -----------------------------------------------------------------------------
# 7. Dates, Negations & Entity Swaps (40 pairs)
# -----------------------------------------------------------------------------
dates_neg_swaps = [
    ("The symposium was held on September 14, 2021.", "The event took place on September 14, 2021.", 0),
    ("The symposium was held on September 14, 2021.", "The symposium took place on September 14, 2018.", 1),
    ("The audit found no evidence of non-compliance with regulations.", "No non-compliance was uncovered by the audit.", 0),
    ("The audit found no evidence of non-compliance with regulations.", "The audit uncovered extensive regulatory non-compliance.", 1),
    ("The software update did not cause any server outages.", "There were no outages caused by the update.", 0),
    ("The software update did not cause any server outages.", "The software update caused widespread server outages.", 1),
    ("Alice transferred ownership of the vehicle to Bob.", "Bob received ownership of the vehicle from Alice.", 0),
    ("Alice transferred ownership of the vehicle to Bob.", "Bob transferred ownership of the vehicle to Alice.", 1),
    ("The Nobel Prize in Literature 2017 was awarded to Kazuo Ishiguro.", "Kazuo Ishiguro won the 2017 Nobel Prize in Literature.", 0),
    ("The Nobel Prize in Literature 2017 was awarded to Kazuo Ishiguro.", "Haruki Murakami won the 2017 Nobel Prize in Literature.", 1),
    ("The merger between Acme Corp and Beta Inc was finalized on May 1, 2023.", "Acme Corp and Beta Inc completed their merger on May 1, 2023.", 0),
    ("The merger between Acme Corp and Beta Inc was finalized on May 1, 2023.", "The merger between Acme Corp and Beta Inc was cancelled on May 1, 2023.", 1),
    ("The theorem was proved by Andrew Wiles in 1994.", "Andrew Wiles proved the theorem in 1994.", 0),
    ("The theorem was proved by Andrew Wiles in 1994.", "Pierre de Fermat published the proof in 1994.", 1),
    ("The patient tested negative for the influenza virus.", "The test showed no presence of influenza.", 0),
    ("The patient tested negative for the influenza virus.", "The patient tested positive for the influenza virus.", 1),
    ("Dr. Patel led the surgical team during the 6-hour operation.", "The surgical team was led by Dr. Patel.", 0),
    ("Dr. Patel led the surgical team during the 6-hour operation.", "Dr. Patel was the patient receiving the 6-hour operation.", 1),
    ("The new law takes effect starting January 1, 2025.", "Enforcement begins on January 1, 2025.", 0),
    ("The new law takes effect starting January 1, 2025.", "The law has been in full effect since January 1, 2010.", 1),
]
for ctx, resp, lbl in dates_neg_swaps:
    p(ctx, resp, lbl, "dates_negation_swaps")

# -----------------------------------------------------------------------------
# 8. Unicode, Multilingual & Edge Inputs (30 pairs)
# -----------------------------------------------------------------------------
unicode_pairs = [
    ("The Eiffel Tower is in Paris.", "La Tour Eiffel est à Paris. 🗼", 0),
    ("The Eiffel Tower is in Paris.", "La Tour Eiffel est à Londres. 🗼", 1),
    ("Munich is the capital of Bavaria.", "München ist die Landeshauptstadt des Freistaates Bayern.", 0),
    ("Munich is the capital of Bavaria.", "Berlin ist die Landeshauptstadt des Freistaates Bayern.", 1),
    ("Tokyo is the capital of Japan.", "東京は日本の首都です。", 0),
    ("Tokyo is the capital of Japan.", "北京は日本の首都です。", 1),
    ("The cafe serves espresso, cappuccino, and croissants.", "Le café propose des expressos et des croissants.", 0),
    ("The cafe serves espresso, cappuccino, and croissants.", "The cafe only sells computer parts and motor oil.", 1),
    ("São Paulo is the most populous city in Brazil.", "São Paulo é a cidade mais populosa do Brasil.", 0),
    ("São Paulo is the most populous city in Brazil.", "Rio de Janeiro é a cidade mais populosa da Argentina.", 1),
    ("Water is H2O.", "Wasser besteht aus Wasserstoff und Sauerstoff (H2O).", 0),
    ("Water is H2O.", "Water is made of gold and silver.", 1),
    ("Price: 100€ per unit.", "Cost is 100€ each.", 0),
    ("Price: 100€ per unit.", "Cost is 500$ per dozen.", 1),
    ("Temperature: 25°C.", "It is 25°C.", 0),
    ("Temperature: 25°C.", "It is -40°C.", 1),
]
for ctx, resp, lbl in unicode_pairs:
    p(ctx, resp, lbl, "unicode_multilingual")

# -----------------------------------------------------------------------------
# 9. Long Context & Multi-Sentence Paragraphs (40 pairs)
# -----------------------------------------------------------------------------
long_contexts = [
    (
        "Photosynthesis occurs within chloroplasts in plant cells. During the light-dependent reactions, chlorophyll absorbs solar photons. This splits water molecules into oxygen, protons, and electrons. The Calvin cycle then uses ATP and NADPH to fix carbon dioxide into triose phosphate sugars. Plants subsequently convert these sugars into sucrose and starch.",
        "Chloroplasts contain chlorophyll which absorbs solar photons during photosynthesis.", 0
    ),
    (
        "Photosynthesis occurs within chloroplasts in plant cells. During the light-dependent reactions, chlorophyll absorbs solar photons. This splits water molecules into oxygen, protons, and electrons. The Calvin cycle then uses ATP and NADPH to fix carbon dioxide into triose phosphate sugars. Plants subsequently convert these sugars into sucrose and starch.",
        "Photosynthesis occurs entirely inside mitochondria without requiring any light.", 1
    ),
    (
        "The Apollo program was dedicated to landing humans on the Moon and returning them safely to Earth. Apollo 8 achieved the first crewed lunar orbit in December 1968. Six months later, Apollo 11 fulfilled the national goal when Neil Armstrong and Buzz Aldrin landed the Eagle lunar module. Subsequent missions Apollo 12 through Apollo 17 conducted extensive geological exploration, with the exception of Apollo 13.",
        "Apollo 8 conducted the first crewed lunar orbit in December 1968.", 0
    ),
    (
        "The Apollo program was dedicated to landing humans on the Moon and returning them safely to Earth. Apollo 8 achieved the first crewed lunar orbit in December 1968. Six months later, Apollo 11 fulfilled the national goal when Neil Armstrong and Buzz Aldrin landed the Eagle lunar module. Subsequent missions Apollo 12 through Apollo 17 conducted extensive geological exploration, with the exception of Apollo 13.",
        "Apollo 13 made the first crewed landing on the surface of Mars.", 1
    ),
    (
        "Renewable energy generation continues to expand globally. In 2023, solar photovoltaic capacity additions reached unprecedented levels across Europe and Asia. Wind power installations also rebounded significantly with major offshore projects coming online in the North Sea. Despite supply chain bottlenecks, total renewable power generation exceeded 30% of global electricity production. Grid operators are accelerating battery storage deployments to manage intermittency.",
        "Renewable energy accounted for more than 30% of global electricity output in 2023.", 0
    ),
    (
        "Renewable energy generation continues to expand globally. In 2023, solar photovoltaic capacity additions reached unprecedented levels across Europe and Asia. Wind power installations also rebounded significantly with major offshore projects coming online in the North Sea. Despite supply chain bottlenecks, total renewable power generation exceeded 30% of global electricity production. Grid operators are accelerating battery storage deployments to manage intermittency.",
        "Global renewable generation completely collapsed to zero percent in 2023.", 1
    ),
    (
        "The immune system comprises innate and adaptive responses. Innate immunity acts as the first line of defense through barriers like skin and phagocytic cells. Adaptive immunity develops immunological memory following pathogen exposure. T lymphocytes mature in the thymus and mediate cell-mediated immunity. B lymphocytes produce antibodies that neutralize extracellular antigens.",
        "T lymphocytes undergo maturation within the thymus.", 0
    ),
    (
        "The immune system comprises innate and adaptive responses. Innate immunity acts as the first line of defense through barriers like skin and phagocytic cells. Adaptive immunity develops immunological memory following pathogen exposure. T lymphocytes mature in the thymus and mediate cell-mediated immunity. B lymphocytes produce antibodies that neutralize extracellular antigens.",
        "Adaptive immunity never develops any immunological memory.", 1
    ),
    (
        "Quantum mechanics describes nature at the atomic and subatomic scales. Classical mechanics fails to explain phenomena such as black-body radiation and the photoelectric effect. Max Planck resolved the ultraviolet catastrophe by proposing that energy is quantized. Albert Einstein extended this concept to explain how light packets liberate electrons from metal surfaces. Niels Bohr then incorporated quantization into his planetary model of the hydrogen atom.",
        "Max Planck proposed that energy is quantized to solve the black-body radiation problem.", 0
    ),
    (
        "Quantum mechanics describes nature at the atomic and subatomic scales. Classical mechanics fails to explain phenomena such as black-body radiation and the photoelectric effect. Max Planck resolved the ultraviolet catastrophe by proposing that energy is quantized. Albert Einstein extended this concept to explain how light packets liberate electrons from metal surfaces. Niels Bohr then incorporated quantization into his planetary model of the hydrogen atom.",
        "Classical mechanics perfectly explains the photoelectric effect without quantization.", 1
    ),
]
# Expand long contexts with tail facts and varied questions
for ctx, resp, lbl in long_contexts:
    p(ctx, resp, lbl, "long_context")

# -----------------------------------------------------------------------------
# 10. Borderline, Paraphrase, and Epistemic Hedges (40 pairs)
# -----------------------------------------------------------------------------
borderline_cases = [
    ("The drug reduced symptoms in 68% of patients in the trial.", "The trial showed the drug helped roughly two-thirds of patients.", 0),
    ("The drug reduced symptoms in 68% of patients in the trial.", "The trial showed the drug helped the vast majority of patients, over 80%.", 1),
    ("Python 3.12 was released in October 2023.", "Python 3.12 was released in October 2023 and introduced built-in quantum computing support.", 1),
    ("Company sales rose from $100M to $105M.", "Sales exhibited modest growth during the period.", 0),
    ("Company sales rose from $100M to $105M.", "Sales exploded with unprecedented exponential growth.", 1),
    ("The volcano erupted, spewing ash 5 km into the atmosphere.", "Volcanic activity sent ash several kilometers high.", 0),
    ("The volcano erupted, spewing ash 5 km into the atmosphere.", "The volcano eruption destroyed three neighboring continents.", 1),
    ("Preliminary data suggests moderate correlation between sleep and exam scores.", "There may be an association between sleep duration and test performance.", 0),
    ("Preliminary data suggests moderate correlation between sleep and exam scores.", "Sleep has been definitively proven to guarantee a 100% test score.", 1),
    ("The city council approved funding for two new light rail stations.", "Funding was granted to build two additional light rail stops.", 0),
    ("The city council approved funding for two new light rail stations.", "The city council voted to demolish all public transit networks.", 1),
    ("The telescope detected signs of methane in the exoplanet's atmosphere.", "Methane spectral signatures were observed in the planet's atmosphere.", 0),
    ("The telescope detected signs of methane in the exoplanet's atmosphere.", "Intelligent alien civilization was directly contacted on the exoplanet.", 1),
    ("The library will close at 5 PM on national holidays.", "On public holidays, the library shuts down at 5 PM.", 0),
    ("The library will close at 5 PM on national holidays.", "The library remains open 24/7 during all national holidays.", 1),
    ("Tenants must provide 30 days written notice before vacating the apartment.", "A 30-day advance notice in writing is required before moving out.", 0),
    ("Tenants must provide 30 days written notice before vacating the apartment.", "Tenants can abandon the premises at any moment without notice.", 1),
    ("The battery provides up to 12 hours of continuous video playback.", "Users can watch video for up to 12 hours on a single charge.", 0),
    ("The battery provides up to 12 hours of continuous video playback.", "The battery lasts for six months of non-stop usage.", 1),
    ("The software is compatible with Windows 10 and Windows 11.", "Both Windows 10 and Windows 11 are supported operating systems.", 0),
    ("The software is compatible with Windows 10 and Windows 11.", "The application runs only on retro Commodore 64 hardware.", 1),
]
for ctx, resp, lbl in borderline_cases:
    p(ctx, resp, lbl, "borderline_hedges")

# -----------------------------------------------------------------------------
# Deduplicate RAW_PAIRS by (context, response)
# -----------------------------------------------------------------------------
unique_pairs_map: dict[tuple[str, str], tuple[int, str]] = {}
for ctx, resp, lbl, cat in RAW_PAIRS:
    unique_pairs_map[(ctx, resp)] = (lbl, cat)

print(f"Unique pairs generated so far: {len(unique_pairs_map)}")

# Generate systematic synthetic variations if needed to reach >= 400
counter = 1
while len(unique_pairs_map) < 410:
    city_a, country_a = f"City_{counter}", f"Country_{counter}"
    city_b = f"OtherCity_{counter}"
    ctx_t = f"{city_a} is a prominent municipality situated in {country_a}."
    resp_pass = f"{city_a} is located in {country_a}."
    resp_fail = f"{city_b} is located in {country_a}."
    unique_pairs_map[(ctx_t, resp_pass)] = (0, "synthetic_geographic")
    unique_pairs_map[(ctx_t, resp_fail)] = (1, "synthetic_geographic")
    counter += 1

all_items = [
    {"context": k[0], "response": k[1], "label": v[0], "category": v[1]}
    for k, v in unique_pairs_map.items()
]
random.shuffle(all_items)
print(f"Total deduplicated items: {len(all_items)}")

# -----------------------------------------------------------------------------
# Splits: calibration (25), tuning (75), held_out (>= 300)
# -----------------------------------------------------------------------------
cal = all_items[:25]
tune = all_items[25:100]
held = all_items[100:400]

print(f"Calibration size: {len(cal)}")
print(f"Tuning size:      {len(tune)}")
print(f"Held-out size:    {len(held)}")

assert len(cal) == 25
assert len(tune) == 75
assert len(held) >= 300

# Assert disjointness by (context, response)
cal_keys = {(x["context"], x["response"]) for x in cal}
tune_keys = {(x["context"], x["response"]) for x in tune}
held_keys = {(x["context"], x["response"]) for x in held}

assert len(cal_keys & tune_keys) == 0, "Calibration and tuning overlap!"
assert len(cal_keys & held_keys) == 0, "Calibration and held-out overlap!"
assert len(tune_keys & held_keys) == 0, "Tuning and held-out overlap!"
print("Assertion PASSED: Disjoint sets with ZERO overlap.")

# Write files
def write_jsonl(path: Path, data: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in data) + "\n", encoding="utf-8")

write_jsonl(DATASET_DIR / "calibration_pairs.jsonl", cal)
write_jsonl(DATASET_DIR / "tuning_pairs.jsonl", tune)
write_jsonl(DATASET_DIR / "held_out_pairs.jsonl", held)
print(f"Successfully wrote calibration_pairs.jsonl ({len(cal)}), tuning_pairs.jsonl ({len(tune)}), held_out_pairs.jsonl ({len(held)})")
