import pandas as pd

CSV_DEFAULT = "../linear-models/gt_course_data.csv"
_LEAKAGE_COLS = ['gpa', 'course', 'term', 'instructor_id']
_INSTRUCTOR_FEATURE_COLS = ['instructor_hist_dfw', 'instructor_course_hist_dfw']


def _prepare(csv_path, ablation):
    df = pd.read_csv(csv_path)

    # department and course level from "DEPT NNNN" course code
    df['dept'] = df['course'].str.extract(r'^([A-Z]+)')
    df['course_level'] = df['course'].str.extract(r'(\d)').astype(float)

    # binary flags for "new" situations, NaN in a hist column means no prior
    df['is_new_course'] = df['course_hist_dfw'].isna().astype(int)
    df['is_new_instructor'] = df['instructor_hist_dfw'].isna().astype(int)
    df['is_new_instructor_course'] = df['instructor_course_hist_dfw'].isna().astype(int)

    # fill NaN hist values with 0 (no history = treat as unknown/zero baseline)
    df['course_hist_dfw'] = df['course_hist_dfw'].fillna(0)
    df['instructor_hist_dfw'] = df['instructor_hist_dfw'].fillna(0)
    df['instructor_course_hist_dfw'] = df['instructor_course_hist_dfw'].fillna(0)

    # One-hot encode semester and department
    df = pd.get_dummies(df, columns=['semester', 'dept'], drop_first=False)
    for col in df.columns:
        if col.startswith('semester_') or col.startswith('dept_'):
            df[col] = df[col].astype(int)

    drop_cols = list(_LEAKAGE_COLS)
    if ablation == 'no_instructor':
        drop_cols += _INSTRUCTOR_FEATURE_COLS + ['is_new_instructor', 'is_new_instructor_course']

    # filter out classes with fewer than 10 students and drop that column
    size_col = 'size_Very Small (Fewer than 10 students)'
    if size_col in df.columns:
        df = df[df[size_col] == 0].drop(columns=[size_col])

    # drop rows missing instructor_id (only 2 rows) or course_level parse failures
    return df.drop(columns=drop_cols).dropna()


def data_loader(csv_path=CSV_DEFAULT, ablation=None):
    # return (X_train, y_train, X_test, y_test) with time-based split
    #(train <= 2023, test >= 2024)

    # ablation flag for dropping instructor history features
    df = _prepare(csv_path, ablation)

    train = df[df['year'] <= 2023]
    test  = df[df['year'] >= 2024]

    return (
        train.drop(columns=['dfw_percent']),
        train['dfw_percent'],
        test.drop(columns=['dfw_percent']),
        test['dfw_percent'],
    )


def time_series_cv_splits(csv_path=CSV_DEFAULT, ablation=None,
                           start_train_end=2016, n_splits=6):
    # Each fold trains on all years <= split_year
    #and tests on split_year + 1

    #returns list of (X_train, y_train, X_test, y_test, test_year)
    df = _prepare(csv_path, ablation)

    splits = []
    for i in range(n_splits):
        split_year = start_train_end + i
        train = df[df['year'] <= split_year]
        test  = df[df['year'] == split_year + 1]
        if len(test) == 0:
            continue
        splits.append((
            train.drop(columns=['dfw_percent']),
            train['dfw_percent'],
            test.drop(columns=['dfw_percent']),
            test['dfw_percent'],
            split_year + 1,
        ))
    return splits
