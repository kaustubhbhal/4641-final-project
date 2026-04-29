import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# this code's sole purpose is to bother course critique's API repeatedly for information
# on every course offered at GaTech
# the list of every course offered at GaTech is contained in all_courses_new.csv

# taken from the course critique network calls as specified in the api spec
BASE_URL = "https://c4citk6s9k.execute-api.us-east-1.amazonaws.com/prod/data/course"

course_list_df = pd.read_csv("all_courses_new.csv", encoding="utf-8")

# all of the weird string parsing things here are because excel -> csv adds a bunch of
# hidden spacing chars
# we want final format ["CS 2110", "CS 3600", ...]
TARGET_COURSES = course_list_df.iloc[:, 0].dropna().astype(str).str.replace('\xa0', ' ').tolist()

total_courses = len(TARGET_COURSES)

# sections per course tracking
all_sections = []

def fetch_course_data(course):
    """Worker function to fetch and parse a single course."""
    try:
        resp = requests.get(BASE_URL, params={"courseID": course}, timeout=10)
        resp.raise_for_status()
        course_data = resp.json().get("raw", [])
    except requests.exceptions.RequestException:
        return [] # return empty list on network error
    except ValueError:
        return [] # return empty list on bad JSON
        
    if not course_data:
        return []
        
    sections = []
    for section in course_data:
        # filter out FERPA-masked rows (very small sections where grades are null)
        if section.get("A") is None:
            continue
            
        # extract percentages
        d = section.get("D") or 0
        f = section.get("F") or 0
        w = section.get("W") or 0
        
        sections.append({
            "course": course,
            "term": section.get("Term"),
            "instructor_id": section.get("instructor_id"),
            "class_size_group": section.get("class_size_group"),
            "gpa": section.get("GPA"),
            "dfw_percent": d + f + w
        })
    return sections

# workers to speed things up without getting rate limited
with ThreadPoolExecutor(max_workers=10) as executor:
    future_to_course = {executor.submit(fetch_course_data, course): course for course in TARGET_COURSES}
    
    for future in as_completed(future_to_course):
        course_name = future_to_course[future]
        try:
            data = future.result()
            all_sections.extend(data)
        except Exception as e:
            print(f"Error processing {course_name}: {e}")

if not all_sections:
    print("ERROR: no data was successfully pulled")
    exit()

df = pd.DataFrame(all_sections)

# split term into semester and year
df[['semester', 'year']] = df['term'].str.split(' ', expand=True)
df['year'] = df['year'].astype(int)

# map semesters to numbers so they sort chronologically
sem_map = {'Spring': 1, 'Summer': 2, 'Fall': 3}
df['sem_num'] = df['semester'].map(sem_map)

# sort the dataframe strictly by time
df = df.sort_values(by=['year', 'sem_num']).reset_index(drop=True)

# calculate rolling averages
df['course_hist_dfw'] = df.groupby('course')['dfw_percent'].transform(
    lambda x: x.expanding().mean().shift(1)
)
df['instructor_hist_dfw'] = df.groupby('instructor_id')['dfw_percent'].transform(
    lambda x: x.expanding().mean().shift(1)
)
df['instructor_course_hist_dfw'] = df.groupby(['instructor_id', 'course'])['dfw_percent'].transform(
    lambda x: x.expanding().mean().shift(1)
)


#print("encoding class sizes...")

df['class_size_group'] = df['class_size_group'].fillna('Unknown').astype(str)
df['class_size_group'] = df['class_size_group'].str.replace('Students', 'students')

df = pd.get_dummies(df, columns=['class_size_group'], drop_first=False)

for col in df.columns:
    if col.startswith('class_size_group_'):
        df[col] = df[col].astype(int)

df.columns = df.columns.str.replace('class_size_group_', 'size_')

# explicitly define the ordered size columns (XS -> XL)
size_cols_ordered = [
    'size_Very Small (Fewer than 10 students)',
    'size_Small (10-20 students)',
    'size_Mid-Size (21-30 students)',
    'size_Large (31-49 students)',
    'size_Very Large (50 students or more)'
]

# ensure all size columns exist (in case one bin never appeared)
for col in size_cols_ordered:
    if col not in df.columns:
        df[col] = 0

# define the base columns to appear first
base_cols = [
    'course', 'term', 'year', 'semester', 'instructor_id', 'gpa', 'dfw_percent',
    'course_hist_dfw', 'instructor_hist_dfw', 'instructor_course_hist_dfw'
]

# aaply the strict column ordering
final_cols = base_cols + size_cols_ordered
df = df[[col for col in final_cols if col in df.columns]]

# save to CSV
df.to_csv("gt_course_data.csv", index=False)
print(f"\nDONE: {len(df)} rows to gt_course_data.csv")