PINOYBOT - LOCAL SETUP

1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Install dependencies:
       py -m pip install -r requirements.txt
4. Copy the annotated CSV into this folder, or keep its full path handy.
5. Train and evaluate the models:
       py train_model.py "2627_CSINTSY_S40B_MC02Dataset.xlsx - all_sentences.csv"
   This creates trained_model.pkl after printing validation comparisons and
   final test metrics.
6. Test the tagging function:
       py pinoybot.py

The model is trained separately from pinoybot.py, as required by the project.
The script uses only word spelling/shape features and the provided labels.
It does not query English/Filipino dictionaries or use an existing language
identification model.

IMPORTANT:
- Keep the CSV unchanged as the original annotation record.
- The CSV's annotation discussion/note columns are not model features.
- The split is grouped by sentence_id to prevent sentence-level leakage.
- The test set is held out until final evaluation.
- Submit the required source files and trained model. The project specification
  says the training dataset itself does not need to be included in the ZIP.
- Pickle files should only be loaded from a trusted source.
