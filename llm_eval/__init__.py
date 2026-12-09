"""Stage 2: ask the LLM about each person and grade its answers (steps 8-11).

    prepare_input    sample -> the questions' input (one row per person)
    templates        the three questions; uses descriptions to remove giveaways
    query            sends questions to the API: answer cache, spending caps
    grader           correct / wrong / refused; uses countries and occupations
    run_eval         asks and grades every question, writes results/<run>/
    score_handcheck  the grader's error rate from our hand-checked sheets
"""
