# Data layer: what was hard

- **Open E-Commerce was not on the server (1 Dec 2026).** The old code expected it under a data root, but the files were never copied over. Downloaded again from Harvard Dataverse; checksums match.
- **Observation windows differ per person.** Everyone exported their data on a different day (Nov 2022 - Mar 2023). For someone who exported early, a December purchase is invisible, so "did not buy" and "data cut off" look the same. Fix: keep only people whose last purchase is on or after the end of the target window. With a 6-month window this kept 2,152 of 5,027 people; with 84 days it keeps 4,521. The sample still leans toward people who kept shopping. An export date in the data would remove this bias.
- **Categories are very fine.** There are 1,871 Amazon categories (SHIRT, PANTS and SOCKS are separate). We take the 20 most common and do not merge them into parent categories.
- **The data has no dated events.** The survey's life changes have no dates. For now the events table is 12 calendar rows written by hand (Prime Day, Black Friday, COVID). The dates were first written from memory; on 2 Dec each one was checked against a source (the `kaynak` column). Memory got one wrong: 2022-10-11 was the Prime Early Access Sale, not Prime Day.
- **History length is very uneven.** Median 210 purchases per person, minimum 1, maximum 4,099.
- **The survey was filled in after the cutoff.** Income, household size and order frequency describe late 2022. The earlier the cutoff, the bigger this leak (for example a 2019 cutoff). Field by field notes are in open-ecommerce/README.md.
- **Interfaces drift when layers are written at the same time.** The first loader renamed survey columns into Turkish and left dates as text; the persona code expected the raw `Q-*` names and the predictors expected datetimes. Switched back to raw names and datetimes.
- **A test run used up a version number.** Running `kos.py` to try the pipeline end to end created `surumler/v001-deneme-data`. Test runs should call the pieces directly, not `kos.py`.
- **The Census API now needs a key.** api.census.gov redirects to a missing-key page. The same tables are in the ACS table-based summary files on www2.census.gov, which need no key.
- **Weighting costs a lot of sample.** People aged 65+ are 3% of the sample but 22% of US adults, so they get large weights. Effective sample size drops from 4,521 to about 1,400.
- **Survey answers do not line up with census categories.** No "some college" answer in the survey; we had to guess where those people answered.
