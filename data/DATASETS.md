# Datasets behind the main human-simulation papers

Widely read papers that simulate people with LLMs, and the data they test on. Sizes were written from memory of the papers; the "we have it" column was checked on disk (2 December 2026).

| paper | data | what is in it | we have it |
|---|---|---|---|
| Argyle et al. 2023, *Out of One, Many* | ANES election survey | demographics, vote, political attitudes | no |
| Santurkar et al. 2023, *OpinionQA* | Pew American Trends Panel | 1,498 opinion questions, 60 groups | no |
| Durmus et al. 2023, *GlobalOpinionQA* | Pew Global Attitudes + World Values Survey | opinions by country | no |
| Park et al. 2024, *Simulations of 1,000 People* | 2-hour interviews + GSS, personality, economic games | interview and answers per person | partly: code and 3,505 ready-made agents; interviews need access approval |
| Toubia et al. 2025, *Twin-2K-500* | 2,058 US adults, ~500 questions over 4 waves | personality, cognitive tests, economic and product preferences | **yes** (2.4 GB) |
| Horton 2023, *Homo Silicus* | classic economics experiments | published results | not needed |
| Aher et al. 2023, *Turing Experiments* | Ultimatum, Milgram, wisdom of crowds | published results | not needed |
| Binz et al. 2025, *Centaur* | Psych-101: 160 psychology experiments | trial-by-trial choices | no |
| Moon et al. 2024, *Anthology* | Pew panel + LLM-written life stories | a persona method | **yes** (code) |
| Chan et al. 2024, *PersonaHub* | 1 billion synthetic personas | one-paragraph people | **yes** (sample + full) |
| Hewitt et al. 2024, *Predicting social science experiments* | TESS experiments | experiment effects | no |
| Brand, Israeli, Ngwe 2023, *Using GPT for market research* | their own surveys | willingness to pay | no |
| **Berke et al. 2024, *Open E-Commerce*** | purchases of 5,027 Amazon customers + survey | real purchases, demographics | **yes: main data** |
| GSS 1972-2024 | General Social Survey | demographics, attitudes | **yes** |
| BFI-2 | 60-item Big Five scale | items, scoring | **yes** |

## What this means

- Most widely read simulation papers use opinion surveys or lab experiments. Open E-Commerce is the open dataset that lets us test against real purchases person by person, so the main pipeline uses it.
- Second candidate: Twin-2K-500. It has ~500 answers per person, but the thing to predict is a survey answer, not a purchase.
- Anthology, PersonaHub, GSS and BFI-2 are persona sources rather than test data; the model layer uses them.

Files are under `/mnt/depo1/omega/research-datasets/`.
