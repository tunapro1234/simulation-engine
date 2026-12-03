# data

Each dataset lives in its own folder with a small `load.py` (loader). Raw files sit under `ham/` and are not committed.

| folder | data | status |
|---|---|---|
| open-ecommerce | Open E-Commerce 1.0, Amazon purchases 2018-2022 | ready (4,521 people × 20 categories, 84 days) |
| rees46 | REES46 multi-category store: views/carts/purchases with category names, brands, prices, Oct-Nov 2019; 5,000 buyers, cutoff 1 Nov, 14 days | on disk, checked (sha256); base rate 0.0064 per person x category |
| taobao | Taobao UserBehavior, views/favourites/carts/buys of ~1M users, 25 Nov - 3 Dec 2017 | loader ready; raw file not downloaded yet (needs a Tianchi account) |
| kuairand-pure | KuaiRand-Pure: Kuaishou short-video exposures, 9 Apr - 8 May 2022; 1.19 M random exposures (402 shares) | on disk (untrusted download, read-only); loader ready; cutoff 1 May 2022, 8 days, fake cutoff 23 Apr; rows off the site |
| kuairec | KuaiRec 2.0: Kuaishou watch time, 5 Jul - 5 Sep 2020; fully observed 1,411 x 3,327 small matrix | on disk (untrusted download, read-only); loader ready; cutoff 22 Aug 2020, 15 days, fake cutoff 7 Aug; rows and captions off the site |
| weights | US adult population weights for the Open E-Commerce survey (ACS 2022) | ready; tried in experiment 2026-12-02-0044-lightgbm-population-weights (inconclusive) |

Datasets used by the main human-simulation papers, with checked paper links, advantages and disadvantages: [datasets.json](datasets.json) (the site's Data page reads it)

What was hard: [NOTES.md](NOTES.md)
