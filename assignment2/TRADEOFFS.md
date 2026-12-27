# Team notes on Tasks 1–2

For Task 4, use **the linear SVM trained on TF-IDF features with URLs removed** as our classical baseline. It had the highest phishing F1 on the validation set (98.11%). We haven't evaluated it on the test set yet.

## Picking up where we left off

- Reuse `train`, `validation` and `test` from §1.5 of [report.ipynb](report.ipynb). If you're working outside the notebook, use `email_id` and `split` in [split_ids.csv](split_ids.csv) to recreate the splits. Keep the original row numbers as IDs when you clean the data.
- For Task 3, use `raw_text` when you need the original email. Draw the zero-shot sample once from the existing test IDs and use the same emails for every set of candidate labels. For a direct comparison, report the other models' scores on that sample separately.
- For Task 4, run the notebook through §2.5 to get the tuned SVM in `best_classical`. Opening the saved notebook shows the results, but you'll need to rerun the relevant cells in a fresh kernel to recreate the model. Pass the strings from `clean_removed` straight to the pipeline. It handles TF-IDF internally.
- Use `tuned_models["Logistic Regression"]` to inspect word weights. The models in `tfidf_models` are the untuned baselines.

## Why we picked the SVM

The validation set contains 2,628 emails, of which 1,647 are legitimate and 981 are phishing attempts. We used each model's default decision threshold.

| Tuned model | Phishing precision | Phishing recall | Phishing F1 | False alarms (FP) | Missed phishing emails (FN) |
|---|---:|---:|---:|---:|---:|
| Linear SVM | 98.16% | 98.06% | **98.11%** | **18** | 19 |
| Logistic Regression | 97.38% | **98.47%** | 97.92% | 26 | **15** |

Logistic regression caught 4 more phishing emails but also flagged 8 more legitimate ones. The two models break even if missing a phishing email costs twice as much as a false alarm. Above that ratio, logistic regression would cost less on this validation set. We don't know the actual costs, so we chose the model with the higher phishing F1.

For Task 4, the SVM's `decision_function` returns a decision score. Don't interpret it as a probability. Lowering the threshold from its default of 0 flags more emails as phishing. Compare FP and FN counts at different thresholds on the validation set. Choose the threshold before reporting test results.

## What we learned from the experiments

| Decision | Results and limitations |
|---|---|
| Group emails with identical cleaned text | We kept every email and prevented identical cleaned messages from appearing in different splits. We used the same groups for cross-validation. Messages with small wording changes can still end up in different splits. |
| Remove URLs | All three classifiers scored slightly higher on validation F1 when we removed URLs than when we replaced them with `urltoken`. Each gain was under 0.15 percentage points. Both versions discard the domain, so we can't tell whether keeping it would help. |
| Compare 9 baselines | For TF-IDF, we tried 2 URL treatments with 3 classifiers. We ran 1 experiment each for CBOW, Skip-gram and GloVe, using logistic regression on 100-dimensional mean vectors throughout. We didn't test Random Forest or Gradient Boosting, so we don't know how they'd compare. |
| Compare TF-IDF with averaged word vectors | With URLs removed and logistic regression as the classifier, validation F1 was 96.11% for TF-IDF, 93.95% for Skip-gram, 93.20% for CBOW and 87.32% for GloVe. Averaging may dilute the influence of a few informative words in a long email. We haven't tested that explanation. |
| Apply log scaling to term frequency | Log TF beat raw TF on mean cross-validation F1 in all 12 pairs with the same classifier, C and class weights. Giving repeated words less influence may explain the gain. For the SVM with C=1 and uniform weights, validation false alarms fell from 24 to 18. Both versions missed 19 phishing emails. |

We tuned both classifiers using 5-fold cross-validation on the training set. Mean phishing F1 ± standard deviation was **0.98002 ± 0.00203** for the SVM and **0.97984 ± 0.00169** for logistic regression. The gap is too small to conclude that the SVM will consistently outperform logistic regression.

## What to check in Task 4

In Task 1, dollar or euro amounts appeared in 32.71% of phishing emails and 12.12% of legitimate emails. In the Word2Vec models we trained on emails, the nearest neighbours of `account` included `bank` and `transfer`. Check whether terms related to money, accounts or urgency appear among the words with the largest positive and negative logistic regression weights. Cleaning removed the currency symbols we saw in the original emails, and word similarity alone can't tell us how a term influenced a prediction.

**Rerun note.** On both Word2Vec training runs, gensim 4.4.0 reported an internal exception in `our_dot_float`. Both runs produced the same metrics and nearest-neighbour rankings, and all vector values were finite. We haven't identified the cause. The TF-IDF experiments with the SVM and logistic regression don't use the Word2Vec results.
