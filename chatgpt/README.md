Diabetes classification

Use Python 3.12. Install the packages listed in requirements.txt in a fresh virtual environment. On macOS use a native Python installation. If XGBoost reports a missing OpenMP library, run brew install libomp in Terminal.

Place MLNN_assignment_data_2026A.xlsx in the data folder beside the code folder. Open the code folder and run

PYTHONDONTWRITEBYTECODE=1 python3 diabetes_pipeline.py

The script reads the Data sheet with headers in Excel row 2. It keeps the first copy of each exact row. Excel rows 15 and 91 contain ages 500 and negative 25. Each pipeline masks ages outside 18 through 100 and zeros in glucose, blood pressure, skin thickness, insulin and BMI. It records eight missing indicators before iterative imputation with BayesianRidge and min max scaling. Each fold learns its own preprocessing.

Both stratified cuts use seed 727. The training draws share 506 rows. A stratified sample of 102 from this overlap is reserved exclusively for log loss curves. The remaining training sizes are 481 and 404. Test sizes are 185 and 262. The test sets overlap, so their results are dependent.

Random Forest and XGBoost each have a plain fit and a search over eight settings using the same five stratified folds within each cut. Mean recall selects the winner with mean F1 breaking ties. XGBoost uses one CPU thread. Curves show the first fifty trees or rounds with marks at one and each tenth step. They do not select settings or contribute to test errors.

The plots folder contains greyscale PNG files at 300 dpi. Descriptive plots use all unique rows after masking and before filling. Boxplots compare negative and positive outcomes. Within each age band, bars show the proportion of positive outcomes for each glucose group. The descriptive boundaries are 100, 125 and 150 mg/dL. Each boundary belongs to the higher group. Missing glucose has its own bar. Numbers show group sizes. Empty groups have no bar or number. A number at the baseline indicates a zero rate.

Confusion matrices show actual classes in rows and predictions in columns. Dashed lines in age plots show overall test error. Age groups use masked ages before filling. Small groups warrant caution.

The file results_summary.json records Excel row numbers, scores, confusion counts, concrete fitted settings, named feature importance, glucose groups and age errors. Unset parameters are omitted. Native booster settings come from save_config(). Each age error rate is the number of incorrect predictions divided by the group size. Empty groups have a null rate.