# data

Each dataset lives in its own folder with a small `load.py` (loader). Raw files sit under `ham/` and are not committed.

| folder | data | status |
|---|---|---|
| open-ecommerce | Open E-Commerce 1.0, Amazon purchases 2018-2022 | ready (4,521 people × 20 categories, 84 days) |
| rees46 | REES46 multi-category store: views/carts/purchases with category names, brands, prices, Oct-Nov 2019; 5,000 buyers, cutoff 1 Nov, 14 days | on disk, checked (sha256); base rate 0.0064 per person x category |
| taobao | Taobao UserBehavior, views/favourites/carts/buys of ~1M users, 25 Nov - 3 Dec 2017 | loader ready; raw file not downloaded yet (needs a Tianchi account) |
| weights | US adult population weights for the Open E-Commerce survey (ACS 2022) | ready; tried in experiment 2026-12-02-0044-lightgbm-population-weights (inconclusive) |

Datasets used by the main human-simulation papers, with checked paper links, advantages and disadvantages: [datasets.json](datasets.json) (the site's Data page reads it)

What was hard: [NOTES.md](NOTES.md)
