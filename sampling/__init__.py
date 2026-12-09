"""Stage 1: choose the people to ask about and measure their Wikipedia coverage.

Steps, in the order they were built (each is a module: python -m sampling.<name>):
    1. fetch_wikidata_people     data/processed/people_sample.csv (early PopQA sample)
    2. build_regions             data/reference/regions.csv
    3. build_country_mappings    data/reference/country_aliases.csv, historical_states.csv
    4. assign_region             region per person (rules also used by step 5)
    5. sample_people             candidate pool, data/processed/study_sample_pilot.csv
    6. find_missing_citizenships data/reference/citizenship_counts.csv; then steps 3
                                 and 5 were re-run so every citizenship held by 50+
                                 candidates is mapped
    7. fetch_coverage            data/processed/coverage_pilot.csv, coverage_full.csv
    7b. fetch_reference_facts    data/processed/reference_facts_full.csv (occupations)
"""
