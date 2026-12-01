# Persona methods: which ones fit this data

Data: Open E-Commerce 1.0 (Berke et al. 2024). One `survey.csv` row per person (22 questions: age, gender, race, Hispanic,
education, income, state, sexual orientation, household size, number of people using the account, order frequency,
cigarettes/marijuana/alcohol, diabetes, wheelchair, life changes in 2021, 5 data-privacy opinions) and Amazon purchases (date,
unit price, quantity, state, product name, category). There are **no** personality, value or economic preference measures.

Source abbreviations: `edsl/` = /srv/omega/edsl/personas/, `old/` = /srv/omega/sim-old/simengine/persona/methods/.

| method | source | what it needs about the person | in this data? | status |
|---|---|---|---|---|
| empty | edsl/baseline, old/baseline.py | nothing | not needed | written (earlier) |
| demographic | old/../sim/prediction.py `profile_text` (talp73 profile) | survey answers | yes | written: each column as a "question: answer" line |
| history_summary | old/../sim/prediction.py `history_text` | past purchases | yes | written |
| argyle | edsl/demographic, old/demographic.py (Argyle et al. 2023) | a demographics row (GSS there) | yes (the person's own survey) | written: the person's own answers instead of a random GSS row, first person |
| anthology | edsl/anthology, old/anthology.py (Moon et al. 2024) | an LLM-written life story, matched on demographics | a story pool exists but has no shopping or link to the person | written (adapted): the "Question/Answer" frame is kept, the story is built from the person's own survey and purchases |
| homo_silicus | edsl/homo_silicus, old/homo_silicus.py (Horton 2023) | a social preference type (selfish, fair...) | no type; the preamble and one-sentence endowment format fit | written (adapted): preamble + age/gender/state/income/frequency in one sentence |
| twin2k | edsl/twin2k, old/twin2k.py (Toubia et al. 2025) | the same person's Twin-2K scale scores and open answers | no (other people) | no data: its format ("a real person's survey answers") is already demographic |
| big5 | edsl/big5_dial_pop, old/big5.py | Big Five scores | no | no data: drawing from the norm distribution would be noise unrelated to the person |
| gps | edsl/gps_survey_pop, old/gps.py | patience, risk, trust, reciprocity | no | no data |
| value_anchor (schwartz) | edsl/schwartz_anchor_pop, old/value_anchor.py | the most important Schwartz value | no | no data |
| construction | edsl/construction, old/construction.py | efficiency / selfishness / inequality dials | no (game preferences) | no data |
| econ_dial_pop | edsl/econ_dial_pop | risk, time discounting, social preference parameters | no | no data |
| gss (GSS row) | DURUM.md, edsl/demographic/prepare.py | GSS 2024 answers | no (other people) | no data: the same format is in argyle with the person's own data |

Warnings:
- **Time leak risk:** the survey was filled in late 2022, after the cutoff (2022-07-01, `data/open-ecommerce/load.py`) and the
  target window. "Income in the last 12 months", household size and stated order frequency also cover the target period.
  Life changes in 2021 are before the cutoff. Which columns stay is the data side's decision; persona code writes whatever comes in.
- Spend is `price × quantity` (only price if there is no quantity). The product name (`title`) is not used; category names stay raw (ABIS_BOOK).
- `argyle` and `homo_silicus` depend on the raw column names (`Q-demos-age` ...); if the data side renames them they silently get shorter.
  `demographic` and `history_summary` do not depend on column names (only `person`, `category`, `date`, `price`).
