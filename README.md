# MovieLens 100K · Ratings-only matrix factorisation

Run genre_gd.py from this folder with Python 3

Training reads user IDs, movie IDs and ratings from each supplied u1.base through u5.base. Each fold starts fresh with zero user vectors and 7 random coordinates per observed movie (seed 42). Every coordinate is trainable. The factor numbers are arbitrary and have no assigned genre meanings.

Each sweep takes 10 gradient steps on users with movies fixed, then 10 steps on movies with users fixed. The loss sums squared prediction errors plus lambda times both squared vector lengths for each observed pair. The default lambda is 0.12, selected by five-fold cross-validation on the ratings-only model. Stop when the absolute change in cost drops below 0.1.

Evaluation uses the matching .test file, clips predictions to 1–5 and uses the training mean for unseen users or movies. The results/free_gd/five_fold folder contains scores.csv and one directory per fold with the cost history and both vector tables. Zero rows for gaps in training IDs are placeholders.

MovieLens 100K is provided by GroupLens. See ml-100k/README for terms and attribution.

5 fold mean RMSE: 0.920331
