Diabetes pipeline

What it does
Reads the MLNN diabetes workbook, repairs the text values, drops exact repeat records, then fits Random Forest and XGBoost (defaults and GridSearchCV) on two stratified splits with training shares of 76 percent and 66 percent, seed 727. It saves Greys pictures at 300 dots per inch in the plots folder and writes results_summary.json beside the script.

Folder layout
The script sits in its own folder. The workbook sits one folder up, inside data:

    project folder
        data
            MLNN_assignment_data_2026A.xlsx
        code
            diabetes_pipeline.py
            requirements.txt
            README.md

Install the packages listed in requirements.txt with pip, then run this from the code folder:

    python diabetes_pipeline.py

The run takes about two to three minutes on two CPU cores.

Excel rows worth knowing about
Excel row 15 has an age of 500, which is impossible. Its outcome is written as the word Neg.
Excel row 91 has an age of minus 25, which is impossible. Its outcome is stored as the number 1.
Neither row is a repeat, so both stay in the 768 records. Inside the pipeline their ages become blank and are filled by the imputer. Row 91 lands in the outer test of both splits, so it appears in the age error tables under the bucket for missing or out of range ages.
Excel rows 771 to 778 are exact copies of rows 80, 265, 267, 311, 418, 459, 555 and 740. They are dropped, which takes 776 records down to 768.

Data handling
Text values are repaired first (units, quotes, comma decimals, the word zero, outcome words). Missing value markers are a question mark, the words missing, null, N/A and None, empty text, and the numeric code minus nine hundred ninety nine (found in blood pressure). All of them become blank cells. Outcomes become 0 for negative and 1 for positive. The larger class is negative at 65.1 percent.

Inside every fit
1. Zeros in glucose, blood pressure, skin thickness, insulin and BMI become blank. Ages outside 18 to 100 become blank. Zero pregnancies stays valid.
2. One isna flag is added for each of the eight features, always the same columns.
3. IterativeImputer with BayesianRidge fills the blanks, seed 727.
4. MinMaxScaler is applied last.

Curve set
The two training portions overlap. A stratified 20 percent of that overlap is held back as the curve set and removed from both training sides. It is never in an outer test, a grid search or an error score. Curves show log loss on this set for 1 to 50 trees or boosting rounds.

Models
Random Forest and XGBoost each run as a default and as a GridSearchCV fit with five shuffled stratified folds. Weights are uniform. XGBoost runs on one thread with logloss. The search refits on ROC AUC.

Outputs
plots folder: patients_bars.png, boxplots_by_outcome.png, pearson_lower_masked.png, glucose_bands_by_age.png, confusion_matrices.png, importance_by_fit.png, age_errors_masked.png, curve_log_loss.png, plus the eight confusion panels as separate files named confusion followed by the split, model and setting, for example confusion_split_76_RF_default.png
results_summary.json: for each of the eight fits, ten scores with Recall and F1 first, confusion counts, fitted settings (settings left unset are left out), the XGBoost booster configuration, importance by feature name, and both age tables (missed diabetics and false alarms). Empty age buckets carry null rates.