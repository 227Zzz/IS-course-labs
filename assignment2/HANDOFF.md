# Assignment 2 handoff

Start with **§3.2, fine-tuning a transformer**, after the validation results at the end of [report.ipynb](report.ipynb). Tasks 1, 2 and §3.1 are complete. We still need to evaluate the tuned SVM on the test set. [TRADEOFFS.md](TRADEOFFS.md) explains why we chose it.

## Set up the notebook

Work from `assignment2/`. We used Python 3.12. In a fresh virtual environment, run `python -m pip install -r requirements.txt` and select that environment as the notebook kernel. For Hugging Face `Trainer`, also run `python -m pip install "accelerate>=1.1.0"`. Our current [requirements.txt](requirements.txt) covers the work through §3.1 and leaves out Accelerate.

If you use Colab or Kaggle, keep the runtime's GPU-enabled PyTorch build. You can start fine-tuning without rerunning Word2Vec, GloVe or the zero-shot models.

## Reuse the same emails

If you've run the notebook through §1.5, use `train`, `validation` and `test` directly. For a separate GPU session, copy [task1.py](task1.py) and [split_ids.csv](split_ids.csv) into the working directory. With pandas imported as `pd`, you can recover the raw inputs in three steps.

1. Import `load_emails` from `task1` and run `rows = load_emails()`. It reads `local/Phishing_Email.csv` if present and otherwise fetches the dataset from Hugging Face.
2. Run `ids = pd.read_csv("split_ids.csv", index_col="email_id")`, then `data = ids.join(rows, validate="one_to_one")`. Starting with the saved IDs keeps only the 17,521 emails we retained.
3. Filter on `data["split"]` using the names below. Keep `email_id` alongside each prediction. It's the zero-based row position in the original file. The CSV's `Unnamed: 0` column skips an ID, so joining on it would misalign the emails.

| Split | Safe (0) | Phishing (1) | Total |
|---|---:|---:|---:|
| `train` | 7,684 | 4,580 | 12,264 |
| `validation` | 1,647 | 981 | 2,628 |
| `test` | 1,647 | 982 | 2,629 |

We kept emails with identical cleaned text in the same split. A fresh random split can separate them even with seed 42.

## Email length

One safe email in the test set (`email_id = 12500`) contains 17,036,692 characters. It raises the mean length of safe emails from 2,006 to 3,558 characters, while the median stays at 1,021. Keep it in the test set and check memory use when tokenising it for Task 3.

## Task 3.2 and the model comparison

Use `raw_text` as input and `label` as the target. Fine-tune a base checkpoint such as `distilbert-base-uncased` with `Trainer` and truncate inputs to 512 tokens. Choose the learning rate and number of epochs on validation data. Plot training and validation loss, record training time and note how many training rows you used if you sampled them.

Check the model card and training data for prior use of this email dataset. Explain how overlap with our test emails could inflate a ready-made detector's score.

Keep the two comparisons separate.

- **Full test set (2,629 emails).** Evaluate the fine-tuned model and the tuned SVM on all test IDs.
- **Shared sample (500 test emails).** Compare both models with the zero-shot runs on exactly the IDs in `zero_sample.index`. To recover them, use `sample_test(test)` from [task3.py](task3.py), or `test.sort_index().sample(n=500, random_state=42)` with `email_id` as the index. Expect 304 safe and 196 phishing emails.

| Zero-shot model | Short labels, phishing F1 | Descriptive labels, phishing F1 |
|---|---:|---:|
| MobileBERT | 42.81% | 20.72% |
| BART | 30.77% | 30.55% |

The 50.97% F1 at the end of §3.1 came from a separate **validation** sample. We tried broader labels and kept both ends of long emails after examining the original errors. Leave that result out of the test comparison.

## Task 4 evaluation

To rebuild the fitted classifiers in a fresh kernel, run Task 1, §2.1 and §2.5 in order. You can skip §§2.2–2.4. The saved notebook shows the results, but the fitted models live in memory.

- Pass `test["clean_removed"]` to `best_classical.predict`. The pipeline handles TF-IDF. The SVM's 98.11% F1 is a validation score. Its five-fold training CV F1 was 0.98002 ± 0.00203.
- Report accuracy, phishing precision, recall and F1 in a table and bar chart. Include training time. Zero-shot models had no task-specific training. The seconds in §3.1 measure inference.
- Compare false alarms and missed phishing emails as you vary the decision threshold on validation data. For the SVM, `decision_function` returns scores with a default threshold of 0. Choose the threshold before evaluating on test data.
- Show the best model's confusion matrix and review about ten missed phishing emails. For the word-weight analysis, use `tuned_models["Logistic Regression"]` from [task2.py](task2.py). Match the `classifier` coefficients to the `tfidf` feature names. Positive weights favour phishing.

## Before submission

Task 5 is still open. Follow the assignment's rules for the local exercise and document the defence and its limitations. Keep all examples offline and remove identifying details.

Run the finished notebook from a fresh kernel. It imports the three Python modules, so make sure the submitted notebook can access their code. If only a notebook is accepted, include the helper definitions in it. Combine both teammates' complete AI dialogue logs into one `.txt` file to submit alongside the notebook.
