"""
Step 6 (the BIOS_RU notes (not in this repository)): bioS-RU -- a wrapper over the bioS generator (data/bios/generate.py is not touched; the wrapper's
existence is a deviation by the owner's decision, 10.10). It reads the world and the people of a bioS stand and renders Russian
realisations: names by a dictionary (first names) and a transliteration rule (middle and last names), values by translation
dictionaries, Russian templates with the name in an oblique case in 3 of 10 frames, Russian dates and questions. All
dictionaries are data files in data/bios_ru/data/, written once by data/bios_ru/build_dicts.py and deterministic from then on.
"""
