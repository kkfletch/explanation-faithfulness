# Raw data (not redistributed)

The raw datasets are not included; their licences do not allow redistribution. Download them
and place them as below, then run `model/run_model.sh`. You only need them to rebuild the
testbed from scratch: every result in the paper can be reproduced from `testbed/out/` and
`results/` without them.

| Dataset | Files | Put them in | Source |
| --- | --- | --- | --- |
| MovieLens 1M | `ratings.dat`, `users.dat`, `movies.dat` | `model/raw/ml-1m/` | https://grouplens.org/datasets/movielens/1m/ |
| Rent the Runway | `renttherunway_final_data.json` | `model/raw/rtr/` | https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit (Misra et al., RecSys 2018) |
| Douban Book, Music, Movie | `users_cleaned.txt`, `bookreviews_cleaned.txt`, `books_cleaned.txt`, `musicreviews_cleaned.txt`, `music_cleaned.txt`, `moviereviews_cleaned.txt`, `movies_cleaned.txt` | `model/raw/douban/` | the cleaned Douban release of Zhu et al. (CIKM 2019): https://www.kaggle.com/datasets/fengzhujoey/douban-datasetratingreviewside-information |

Filtering (applied by `fairexp.prepare`): Rent the Runway drops rows missing rating, age,
weight or height and halves ratings to 1-5; Douban keeps users with a location, joined on `UID`.
