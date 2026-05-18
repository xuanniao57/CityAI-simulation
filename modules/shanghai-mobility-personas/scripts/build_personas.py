from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - runtime environment hint
    raise SystemExit(
        "pyarrow is required. Use the urban-mobility conda environment or install pyarrow."
    ) from exc


ACTIVITY_LABELS = {
    "rest": "睡眠/休息",
    "home": "居家",
    "commute": "通勤",
    "work": "工作",
    "mobile_work": "移动工作",
    "study": "学习",
    "dining": "餐饮",
    "leisure": "休闲社交",
    "care": "家庭照护",
    "errands": "生活办事",
}

ACTIVITY_ORDER = list(ACTIVITY_LABELS.keys())

SCENE_RULES = [
    ("work", ["办公", "公司", "商务", "产业园", "工业园", "写字楼", "园区"]),
    ("dining", ["美食", "餐饮", "小吃", "快餐", "咖啡", "饮品", "茶饮"]),
    ("leisure", ["休闲", "娱乐", "景点", "运动", "健身", "文化", "影院", "公园", "酒吧"]),
    ("errands", ["购物", "生活服务", "医疗", "银行", "政务", "维修", "超市", "便利店"]),
    ("study", ["教育", "学校", "培训", "大学", "中学", "小学"]),
    ("commute", ["交通", "地铁", "公交", "火车", "机场", "停车", "客运"]),
    ("home", ["住宅", "小区", "公寓", "房地产", "宿舍"]),
]

DEFAULT_CENSUS_OCCUPATION_XLS = r"C:\Users\18029\Downloads\BNJc-4-6a.xls"
DEFAULT_CENSUS_INDUSTRY_AGE_XLS = [
    r"C:\Users\18029\Downloads\BNJc-4-5a.xls",
    r"C:\Users\18029\Downloads\BNJc-4-5b.xls",
    r"C:\Users\18029\Downloads\BNJc-4-5c.xls",
]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build Shanghai mobility persona data.")
    parser.add_argument("--lbs-root", default=r"D:\wus项目\上海7天lbs", help="LBS data root.")
    parser.add_argument("--out-json", default=str(project_root / "data" / "personas.json"))
    parser.add_argument("--out-js", default=str(project_root / "data" / "personas.js"))
    parser.add_argument("--population-rows", type=int, default=220_000)
    parser.add_argument("--max-row-groups-per-day", type=int, default=2)
    parser.add_argument(
        "--occupation-min-sample-users",
        type=int,
        default=30,
        help="Minimum sampled users required to keep one job x gender x age occupation cell.",
    )
    parser.add_argument(
        "--census-occupation-xls",
        default=DEFAULT_CENSUS_OCCUPATION_XLS,
        help="Shanghai 7th census table for occupation middle categories, such as BNJc-4-6a.xls.",
    )
    parser.add_argument(
        "--census-industry-age-xls",
        nargs="*",
        default=DEFAULT_CENSUS_INDUSTRY_AGE_XLS,
        help="Shanghai 7th census industry-by-age tables, such as BNJc-4-5a/b/c.xls.",
    )
    return parser.parse_args()


def compact_value(value: Any) -> str:
    if pd.isna(value):
        return "未知"
    text = str(value).strip()
    return text if text else "未知"


def safe_top_counts(series: pd.Series, top: int = 8) -> list[dict[str, Any]]:
    cleaned = series.dropna().map(compact_value)
    total_count = int(cleaned.shape[0])
    if total_count == 0:
        return []
    rows = []
    for label, count in cleaned.value_counts().head(top).items():
        rows.append({"label": str(label), "count": int(count), "share": round(count / total_count, 4)})
    return rows


def parse_age_midpoint(age_group: Any) -> float | None:
    text = compact_value(age_group)
    numbers = [int(item) for item in re.findall(r"\d+", text)]
    if len(numbers) >= 2:
        return (numbers[0] + numbers[1]) / 2
    if len(numbers) == 1:
        return float(numbers[0])
    return None


def normalize_gender_label(value: Any) -> str:
    mapping = {
        1: "男",
        1.0: "男",
        "1": "男",
        "1.0": "男",
        0: "女",
        0.0: "女",
        "0": "女",
        "0.0": "女",
        "男": "男",
        "女": "女",
    }
    if value in mapping:
        return mapping[value]
    text = compact_value(value)
    return mapping.get(text, "未知")


def numeric_median(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return 0.0
    return round(float(numeric.median()), 2)


def numeric_mean(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return 0.0
    return round(float(numeric.mean()), 2)


def positive_rate(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0)
    if numeric.empty:
        return 0.0
    return round(float(numeric.gt(0).mean()), 4)


def top_non_unknown_value(series: pd.Series) -> tuple[str, float]:
    cleaned = series.dropna().map(compact_value)
    cleaned = cleaned[cleaned.ne("未知")]
    if cleaned.empty:
        return "未知", 0.0
    counts = cleaned.value_counts()
    label = str(counts.index[0])
    share = round(float(counts.iloc[0] / cleaned.shape[0]), 4)
    return label, share


def format_peak_hours(hours: list[int]) -> str:
    if not hours:
        return "样本不足"
    return "、".join(f"{hour:02d}:00" for hour in sorted(hours))


def top_activity_labels(activity_starts: dict[str, int], top: int = 3) -> list[str]:
    ranked = sorted(activity_starts.items(), key=lambda item: (-item[1], item[0]))
    return [ACTIVITY_LABELS.get(label, label) for label, count in ranked[:top] if count > 0]


def infer_mobility_hints(row: pd.Series) -> list[str]:
    hints: list[str] = []
    if float(row.get("deliveryRate", 0.0)) >= 0.08:
        hints.append("电动车/即时配送")
    if float(row.get("driverRate", 0.0)) >= 0.08:
        hints.append("机动车营运")
    if float(row.get("subwayWorkdayMedian", 0.0)) >= 1.0 or float(row.get("subwayTotalMedian", 0.0)) >= 4.0:
        hints.append("地铁")
    if float(row.get("carRate", 0.0)) >= 0.2:
        hints.append("私家车")
    if not hints:
        hints.append("步行/公交/短链路")
    return hints[:3]


def summarize_cell_rhythm(sample: dict[str, Any]) -> str:
    matched_rows = int(sample.get("matchedRows", 0) or 0)
    peaks = sample.get("peakStartHours", [])
    top_activities = top_activity_labels(sample.get("activityStarts", {}))
    if matched_rows < 100:
        return "7天停留样本偏少，当前节律以职业/年龄/性别规则推断为主。"
    if any(6 <= hour <= 9 for hour in peaks) and any(17 <= hour <= 20 for hour in peaks):
        return f"停留开始时段呈现早晚双峰，主要活动起点偏向 {'、'.join(top_activities) or '工作/居家'}。"
    if any(hour >= 20 or hour <= 2 for hour in peaks):
        return f"停留开始时段明显晚移，主要活动起点偏向 {'、'.join(top_activities) or '夜间工作/休闲'}。"
    if peaks and all(9 <= hour <= 18 for hour in peaks):
        return f"停留开始主要集中在日间，整体更接近标准白班节律，活动起点偏向 {'、'.join(top_activities) or '工作'}。"
    return f"停留开始高峰集中在 {format_peak_hours(peaks)}，主要活动起点偏向 {'、'.join(top_activities) or '工作/生活办事'}。"


def build_occupation_cell_catalog(population: pd.DataFrame, min_sample_users: int) -> dict[str, Any]:
    if population.empty or "uuid" not in population.columns:
        return {
            "summary": {
                "observedJobClassCount": 0,
                "observedJobClasses": [],
                "knownOccupationUsers": 0,
                "potentialCells": 0,
                "retainedCells": 0,
                "minSampleUsers": min_sample_users,
            },
            "cells": [],
            "uuidToCell": {},
        }

    working = population.copy()
    working["job_label"] = working.get("job", pd.Series(dtype="object")).map(compact_value)
    working["age_label"] = working.get("age_group", pd.Series(dtype="object")).map(compact_value)
    working["gender_label"] = working.get("gender_label", pd.Series(dtype="object")).map(compact_value)
    eligible = working[
        working["uuid"].notna()
        & working["job_label"].ne("未知")
        & working["age_label"].ne("未知")
        & working["gender_label"].isin(["男", "女"])
    ].copy()
    if eligible.empty:
        return {
            "summary": {
                "observedJobClassCount": 0,
                "observedJobClasses": [],
                "knownOccupationUsers": 0,
                "potentialCells": 0,
                "retainedCells": 0,
                "minSampleUsers": min_sample_users,
            },
            "cells": [],
            "uuidToCell": {},
        }

    group_counts = (
        eligible.groupby(["job_label", "gender_label", "age_label"], dropna=False)
        .size()
        .reset_index(name="sampleUsers")
        .sort_values(["sampleUsers", "job_label", "gender_label", "age_label"], ascending=[False, True, True, True])
        .reset_index(drop=True)
    )
    kept_groups = group_counts[group_counts["sampleUsers"] >= min_sample_users].copy().reset_index(drop=True)
    if kept_groups.empty:
        return {
            "summary": {
                "observedJobClassCount": int(eligible["job_label"].nunique()),
                "observedJobClasses": sorted(eligible["job_label"].dropna().astype(str).unique().tolist()),
                "knownOccupationUsers": int(eligible["uuid"].astype(str).nunique()),
                "potentialCells": int(group_counts.shape[0]),
                "retainedCells": 0,
                "minSampleUsers": min_sample_users,
            },
            "cells": [],
            "uuidToCell": {},
        }

    key_to_id: dict[tuple[str, str, str], str] = {}
    for index, row in kept_groups.iterrows():
        key = (str(row["job_label"]), str(row["gender_label"]), str(row["age_label"]))
        key_to_id[key] = f"occupation-cell-{index + 1:04d}"

    eligible["occupationKey"] = list(zip(eligible["job_label"], eligible["gender_label"], eligible["age_label"]))
    eligible = eligible[eligible["occupationKey"].isin(key_to_id.keys())].copy()
    eligible["cellId"] = eligible["occupationKey"].map(key_to_id)

    known_user_count = int(eligible["uuid"].astype(str).nunique())
    cells: list[dict[str, Any]] = []
    for cell_id, frame in eligible.groupby("cellId", sort=False):
        sample_users = int(frame["uuid"].astype(str).nunique())
        job_label = str(frame["job_label"].iloc[0])
        gender_label = str(frame["gender_label"].iloc[0])
        age_label = str(frame["age_label"].iloc[0])
        income_label, income_share = top_non_unknown_value(frame.get("income_price_between", pd.Series(dtype="object")))
        education_label, education_share = top_non_unknown_value(frame.get("education_level", pd.Series(dtype="object")))
        kids_label, kids_share = top_non_unknown_value(frame.get("kids_stage", pd.Series(dtype="object")))
        indicators = {
            "subwayWorkdayMedian": numeric_median(frame.get("subway_workday_times", pd.Series(dtype="float"))),
            "subwayWeekendMedian": numeric_median(frame.get("subway_weekend_times", pd.Series(dtype="float"))),
            "subwayTotalMedian": numeric_median(frame.get("subway_times", pd.Series(dtype="float"))),
            "carRate": positive_rate(frame.get("have_car", pd.Series(dtype="float"))),
            "deliveryRate": positive_rate(frame.get("is_deliveryman", pd.Series(dtype="float"))),
            "driverRate": positive_rate(frame.get("is_driver", pd.Series(dtype="float"))),
            "airportMean": numeric_mean(frame.get("airport_times", pd.Series(dtype="float"))),
            "railwayMean": numeric_mean(frame.get("railway_times", pd.Series(dtype="float"))),
        }
        cells.append(
            {
                "id": cell_id,
                "title": f"{job_label} / {gender_label} / {age_label}",
                "demographics": {"job": job_label, "gender": gender_label, "age": age_label},
                "sampleUsers": sample_users,
                "sampleShare": round(sample_users / len(population), 4),
                "shareAmongKnownOccupationUsers": round(sample_users / known_user_count, 4),
                "topIncomeBand": {"label": income_label, "share": income_share},
                "topEducationLevel": {"label": education_label, "share": education_share},
                "topKidsStage": {"label": kids_label, "share": kids_share},
                "populationIndicators": indicators,
                "mobilityHints": infer_mobility_hints(pd.Series(indicators)),
            }
        )

    uuid_to_cell = dict(
        eligible.drop_duplicates(subset=["uuid"])[["uuid", "cellId"]]
        .astype({"uuid": "string", "cellId": "string"})
        .itertuples(index=False, name=None)
    )
    return {
        "summary": {
            "observedJobClassCount": int(eligible["job_label"].nunique()),
            "observedJobClasses": sorted(eligible["job_label"].dropna().astype(str).unique().tolist()),
            "knownOccupationUsers": known_user_count,
            "potentialCells": int(group_counts.shape[0]),
            "retainedCells": int(len(cells)),
            "minSampleUsers": min_sample_users,
            "censusAlignmentNote": "当前LBS人口表的 job 只有观测到的粗职业类别，不足以直接声称等于七普职业中类；更稳妥的做法是先生成 job x gender x age 的LBS底表，再叠加外部普查职业中类映射。",
        },
        "cells": cells,
        "uuidToCell": uuid_to_cell,
    }


def clean_census_label(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\u3000", " ").strip()
    return re.sub(r"\s+", "", text)


def census_number(value: Any) -> int:
    if pd.isna(value):
        return 0
    text = str(value).replace(",", "").strip()
    if not text:
        return 0
    try:
        return int(round(float(text)))
    except ValueError:
        return 0


def read_census_xls(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    if not path.exists():
        return None, f"file not found: {path}"
    try:
        return pd.read_excel(path, header=None, engine="xlrd"), None
    except ImportError as exc:
        return None, f"xlrd is required to read .xls census tables: {exc}"
    except Exception as exc:  # pragma: no cover - defensive for local Excel quirks
        return None, f"failed to read {path}: {type(exc).__name__}: {exc}"


def census_settlement_type(title: str) -> str:
    for label in ["城市", "镇", "乡村"]:
        if f"（{label}）" in title or f"({label})" in title:
            return label
    return "未知"


def census_leaf_columns(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, int]]:
    major_by_col: list[str] = []
    current_major = ""
    for col in range(frame.shape[1]):
        label = clean_census_label(frame.iat[2, col]) if frame.shape[0] > 2 else ""
        if label:
            current_major = label
        major_by_col.append(current_major)

    leaves: list[dict[str, Any]] = []
    major_total_columns: dict[str, int] = {}
    for col in range(1, frame.shape[1]):
        major_group = major_by_col[col]
        sub_label = clean_census_label(frame.iat[3, col]) if frame.shape[0] > 3 else ""
        if not major_group or major_group in {"合计", "地区性别", "年龄性别"}:
            continue
        if sub_label == "小计":
            major_total_columns[major_group] = col
            continue
        label = sub_label or major_group
        if not label or label in {"合计", "小计"}:
            continue
        leaves.append({"column": col, "majorGroup": major_group, "label": label})
    return leaves, major_total_columns


def read_census_occupation_table(path: Path) -> dict[str, Any]:
    frame, error = read_census_xls(path)
    if frame is None:
        return {
            "available": False,
            "source": str(path),
            "error": error,
            "summary": {"occupationMiddleCategoryCount": 0},
            "occupationCategories": [],
            "cityGenderRows": [],
            "districtTotals": [],
        }

    title = clean_census_label(frame.iat[0, 0])
    leaf_columns, major_total_columns = census_leaf_columns(frame)
    categories = [
        {
            "id": f"census-occupation-{index + 1:03d}",
            "majorGroup": str(item["majorGroup"]),
            "label": str(item["label"]),
            "sourceColumn": int(item["column"]),
        }
        for index, item in enumerate(leaf_columns)
    ]
    category_by_column = {item["sourceColumn"]: item for item in categories}

    current_gender = "合计"
    city_rows: list[dict[str, Any]] = []
    district_totals: list[dict[str, Any]] = []
    for row_index in range(4, frame.shape[0]):
        row_label = clean_census_label(frame.iat[row_index, 0])
        if not row_label:
            continue
        if row_label == "总计":
            current_gender = "合计"
            region = "全市"
            gender = "合计"
        elif row_label in {"男", "女"}:
            current_gender = row_label
            region = "全市"
            gender = row_label
        else:
            region = row_label
            gender = current_gender

        occupation_counts = {
            category_by_column[col]["id"]: census_number(frame.iat[row_index, col])
            for col in category_by_column
        }
        major_counts = {
            major_group: census_number(frame.iat[row_index, col])
            for major_group, col in major_total_columns.items()
        }
        row = {
            "region": region,
            "gender": gender,
            "employed": census_number(frame.iat[row_index, 1]),
            "occupationCounts": occupation_counts,
            "majorGroupCounts": major_counts,
        }
        if region == "全市":
            city_rows.append(row)
        else:
            district_totals.append({"district": region, "gender": gender, "employed": row["employed"]})

    city_by_gender = {row["gender"]: row for row in city_rows}
    all_counts = city_by_gender.get("合计", {}).get("occupationCounts", {})
    top_categories = []
    for category in categories:
        count = int(all_counts.get(category["id"], 0))
        top_categories.append(
            {
                "occupationCategoryId": category["id"],
                "occupation": category["label"],
                "majorGroup": category["majorGroup"],
                "employed": count,
            }
        )
    top_categories = sorted(top_categories, key=lambda item: (-item["employed"], item["occupation"]))[:12]

    return {
        "available": True,
        "source": str(path),
        "title": title,
        "unit": clean_census_label(frame.iat[1, 0]),
        "settlementType": census_settlement_type(title),
        "summary": {
            "occupationMiddleCategoryCount": len(categories),
            "cityEmployed": city_by_gender.get("合计", {}).get("employed", 0),
            "maleEmployed": city_by_gender.get("男", {}).get("employed", 0),
            "femaleEmployed": city_by_gender.get("女", {}).get("employed", 0),
            "districtCount": len({row["district"] for row in district_totals if row["gender"] == "合计"}),
            "topOccupationCategories": top_categories,
        },
        "occupationCategories": categories,
        "cityGenderRows": city_rows,
        "districtTotals": district_totals,
    }


def read_census_industry_age_tables(paths: list[Path]) -> dict[str, Any]:
    tables: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for path in paths:
        frame, error = read_census_xls(path)
        if frame is None:
            errors.append({"source": str(path), "error": error or "unknown error"})
            continue
        title = clean_census_label(frame.iat[0, 0])
        leaf_columns, _ = census_leaf_columns(frame)
        settlement_type = census_settlement_type(title)
        current_gender = "合计"
        totals_by_gender: dict[str, int] = {}
        age_sex_rows: list[dict[str, Any]] = []
        for row_index in range(4, frame.shape[0]):
            row_label = clean_census_label(frame.iat[row_index, 0])
            if not row_label:
                continue
            if row_label == "总计":
                current_gender = "合计"
                gender = "合计"
                age_group = "合计"
            elif row_label in {"男", "女"}:
                current_gender = row_label
                gender = row_label
                age_group = "合计"
            else:
                gender = current_gender
                age_group = row_label
            count = census_number(frame.iat[row_index, 1])
            if age_group == "合计":
                totals_by_gender[gender] = count
            age_sex_rows.append({"gender": gender, "age": age_group, "employed": count})

        for row in age_sex_rows:
            denominator = totals_by_gender.get(row["gender"], totals_by_gender.get("合计", 0))
            row["shareWithinGender"] = round(row["employed"] / denominator, 4) if denominator else 0.0

        tables.append(
            {
                "source": str(path),
                "title": title,
                "unit": clean_census_label(frame.iat[1, 0]),
                "settlementType": settlement_type,
                "industryLeafCategoryCount": len(leaf_columns),
                "totalEmployed": totals_by_gender.get("合计", 0),
                "ageSexRows": age_sex_rows,
            }
        )

    return {
        "summary": {
            "availableTableCount": len(tables),
            "tables": [
                {
                    "source": table["source"],
                    "title": table["title"],
                    "settlementType": table["settlementType"],
                    "totalEmployed": table["totalEmployed"],
                    "industryLeafCategoryCount": table["industryLeafCategoryCount"],
                }
                for table in tables
            ],
            "errors": errors,
        },
        "modelNotes": [
            "4-5a/b/c 是行业大类及细分行业 x 年龄 x 性别表，不是职业中类表。",
            "它们可作为年龄结构和就业人口口径参照，但不能直接替代职业中类 x 年龄交叉表。",
        ],
        "tables": tables,
    }


def counter_age_profile(counter: Counter[str]) -> list[dict[str, Any]]:
    total = int(sum(counter.values()))
    if total <= 0:
        return []
    rows = []
    for age_label, count in sorted(counter.items(), key=lambda item: (parse_age_midpoint(item[0]) or 999, item[0])):
        rows.append({"age": age_label, "sampleUsers": int(count), "share": round(count / total, 4)})
    return rows


def build_lbs_age_profile_lookup(population: pd.DataFrame) -> dict[str, Any]:
    if population.empty:
        return {"availableJobs": [], "jobGenderAge": {}, "genderAge": {}, "allAge": Counter()}
    working = population.copy()
    working["job_label"] = working.get("job_label", working.get("job", pd.Series(dtype="object"))).map(compact_value)
    working["age_label"] = working.get("age_label", working.get("age_group", pd.Series(dtype="object"))).map(compact_value)
    working["gender_label"] = working.get("gender_label", working.get("gender", pd.Series(dtype="object"))).map(normalize_gender_label)
    eligible = working[
        working["job_label"].ne("未知")
        & working["age_label"].ne("未知")
        & working["gender_label"].isin(["男", "女"])
    ].copy()
    job_gender_age: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    gender_age: dict[str, Counter[str]] = defaultdict(Counter)
    all_age: Counter[str] = Counter()
    if eligible.empty:
        return {"availableJobs": [], "jobGenderAge": job_gender_age, "genderAge": gender_age, "allAge": all_age}

    counts = eligible.groupby(["job_label", "gender_label", "age_label"], dropna=False).size().reset_index(name="sampleUsers")
    for row in counts.itertuples(index=False):
        job = str(row.job_label)
        gender = str(row.gender_label)
        age = str(row.age_label)
        count = int(row.sampleUsers)
        job_gender_age[(job, gender)][age] += count
        gender_age[gender][age] += count
        all_age[age] += count
    return {
        "availableJobs": sorted(eligible["job_label"].dropna().astype(str).unique().tolist()),
        "jobGenderAge": job_gender_age,
        "genderAge": gender_age,
        "allAge": all_age,
    }


def filter_available_jobs(candidates: list[str], available_jobs: set[str]) -> list[str]:
    seen: set[str] = set()
    filtered = []
    for candidate in candidates:
        if candidate in available_jobs and candidate not in seen:
            filtered.append(candidate)
            seen.add(candidate)
    return filtered


def choose_lbs_job_candidates(major_group: str, occupation: str, available_jobs: set[str]) -> tuple[list[str], str]:
    text = f"{major_group}{occupation}"
    rules: list[tuple[list[str], list[str], str]] = [
        (["中国共产党", "国家机关", "民主党派", "人民团体", "基层群众自治", "机关负责人", "安全和消防"], ["政府工作人员", "写字楼白领"], "keyword-proxy"),
        (["教学"], ["教育行业工作人员"], "keyword-proxy"),
        (["卫生专业", "健康服务"], ["医院工作人员"], "keyword-proxy"),
        (["经济和金融", "金融服务"], ["金融工作人员", "写字楼白领"], "keyword-proxy"),
        (["房地产"], ["房产中介人员"], "keyword-proxy"),
        (["批发与零售", "批发", "零售"], ["购物行业工作人员"], "keyword-proxy"),
        (["住宿", "餐饮"], ["酒店行业工作人员", "餐饮行业工作人员"], "keyword-proxy"),
        (["文化", "体育", "娱乐", "文学艺术"], ["娱乐行业工作人员", "景区工作人员"], "keyword-proxy"),
        (["居民服务"], ["丽人行业工作人员", "自由职业者"], "keyword-proxy"),
        (["交通运输", "仓储", "邮政", "航空", "飞机", "船舶"], ["机场工作人员", "外卖员", "自由职业者"], "keyword-proxy"),
        (["修理", "汽车"], ["汽车保养行业工作人员", "工厂蓝领工"], "keyword-proxy"),
        (["信息传输", "软件", "互联网", "工程技术", "科学研究", "专业技术", "办事人员", "法律", "新闻出版"], ["写字楼白领"], "keyword-proxy"),
        (["农业", "林业", "畜牧", "渔业", "农林牧渔"], ["工厂蓝领工", "自由职业者"], "low-confidence-proxy"),
        (["生产", "制造", "加工", "采矿", "建筑施工", "机械", "金属", "纺织", "医药制造", "化学", "电力", "热力", "水生产"], ["工厂蓝领工"], "keyword-proxy"),
        (["其他"], ["自由职业者"], "low-confidence-proxy"),
    ]
    for keywords, candidates, quality in rules:
        if any(keyword in text for keyword in keywords):
            filtered = filter_available_jobs(candidates, available_jobs)
            if filtered:
                return filtered, quality

    major_rules = [
        ("负责人", ["政府工作人员", "写字楼白领"], "major-group-proxy"),
        ("专业技术人员", ["写字楼白领"], "major-group-proxy"),
        ("办事人员", ["写字楼白领", "政府工作人员"], "major-group-proxy"),
        ("社会生产服务和生活服务人员", ["餐饮行业工作人员", "购物行业工作人员", "自由职业者"], "major-group-proxy"),
        ("农、林、牧、渔业生产及辅助人员", ["工厂蓝领工", "自由职业者"], "low-confidence-proxy"),
        ("生产制造及有关人员", ["工厂蓝领工"], "major-group-proxy"),
    ]
    for keyword, candidates, quality in major_rules:
        if keyword in major_group:
            filtered = filter_available_jobs(candidates, available_jobs)
            if filtered:
                return filtered, quality
    filtered = filter_available_jobs(["自由职业者", "写字楼白领"], available_jobs)
    return filtered, "gender-age-fallback" if not filtered else "low-confidence-proxy"


def estimate_lbs_age_profile(
    lookup: dict[str, Any], candidate_jobs: list[str], gender: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    counter: Counter[str] = Counter()
    used_jobs = []
    for job in candidate_jobs:
        job_counter = lookup["jobGenderAge"].get((job, gender), Counter())
        if job_counter:
            counter.update(job_counter)
            used_jobs.append(job)
    if counter:
        return counter_age_profile(counter), {
            "source": "lbs-job-gender-proxy",
            "usedJobs": used_jobs,
            "sampleUsers": int(sum(counter.values())),
        }

    gender_counter = lookup["genderAge"].get(gender, Counter())
    if gender_counter:
        return counter_age_profile(gender_counter), {
            "source": "lbs-gender-age-fallback",
            "usedJobs": [],
            "sampleUsers": int(sum(gender_counter.values())),
        }

    all_counter = lookup.get("allAge", Counter())
    return counter_age_profile(all_counter), {
        "source": "lbs-overall-age-fallback",
        "usedJobs": [],
        "sampleUsers": int(sum(all_counter.values())),
    }


def assemble_census_occupation_atlas(
    census_occupation: dict[str, Any], census_industry_age: dict[str, Any], population: pd.DataFrame
) -> dict[str, Any]:
    if not census_occupation.get("available"):
        return {
            "summary": {
                "available": False,
                "source": census_occupation.get("source"),
                "error": census_occupation.get("error"),
            },
            "modelNotes": ["未找到可读取的七普职业中类表，已保留 LBS occupationAtlas 作为底表。"],
            "occupationCategories": [],
            "occupationSexCells": [],
            "estimatedAgeCells": [],
            "industryAgeReference": census_industry_age,
        }

    age_lookup = build_lbs_age_profile_lookup(population)
    available_jobs = set(age_lookup.get("availableJobs", []))
    categories = census_occupation.get("occupationCategories", [])
    city_by_gender = {row["gender"]: row for row in census_occupation.get("cityGenderRows", [])}
    all_row = city_by_gender.get("合计", {})
    all_counts = all_row.get("occupationCounts", {})
    gender_totals = {gender: city_by_gender.get(gender, {}).get("employed", 0) for gender in ["男", "女"]}

    occupation_sex_cells: list[dict[str, Any]] = []
    estimated_age_cells: list[dict[str, Any]] = []
    for category in categories:
        occupation = category["label"]
        major_group = category["majorGroup"]
        candidate_jobs, proxy_quality = choose_lbs_job_candidates(major_group, occupation, available_jobs)
        occupation_total = int(all_counts.get(category["id"], 0))
        for gender in ["男", "女"]:
            gender_row = city_by_gender.get(gender, {})
            gender_count = int(gender_row.get("occupationCounts", {}).get(category["id"], 0))
            if gender_count <= 0:
                continue
            age_profile, age_source = estimate_lbs_age_profile(age_lookup, candidate_jobs, gender)
            cell_id = f"{category['id']}-{gender}"
            top_age_profile = sorted(age_profile, key=lambda item: (-item["share"], item["age"]))[:5]
            occupation_sex_cells.append(
                {
                    "id": cell_id,
                    "occupationCategoryId": category["id"],
                    "title": f"{occupation} / {gender}",
                    "majorGroup": major_group,
                    "occupation": occupation,
                    "gender": gender,
                    "censusEmployed": gender_count,
                    "shareAmongGenderEmployed": round(gender_count / gender_totals.get(gender, 1), 4)
                    if gender_totals.get(gender)
                    else 0.0,
                    "shareWithinOccupation": round(gender_count / occupation_total, 4) if occupation_total else 0.0,
                    "lbsProxyJobs": candidate_jobs,
                    "lbsProxyQuality": proxy_quality,
                    "ageProfileSource": age_source,
                    "topEstimatedAgeProfile": top_age_profile,
                }
            )
            for age_row in age_profile:
                estimated_count = int(round(gender_count * float(age_row["share"])))
                if estimated_count <= 0:
                    continue
                estimated_age_cells.append(
                    {
                        "id": f"{cell_id}-{age_row['age']}",
                        "occupationCategoryId": category["id"],
                        "majorGroup": major_group,
                        "occupation": occupation,
                        "gender": gender,
                        "age": age_row["age"],
                        "officialOccupationSexCount": gender_count,
                        "estimatedCount": estimated_count,
                        "estimatedShareWithinOccupationSex": age_row["share"],
                        "lbsAgeSampleUsers": age_row["sampleUsers"],
                        "lbsProxyJobs": candidate_jobs,
                        "lbsProxyQuality": proxy_quality,
                        "ageProfileSource": age_source["source"],
                    }
                )

    return {
        "summary": {
            "available": True,
            "source": census_occupation.get("source"),
            "title": census_occupation.get("title"),
            "settlementType": census_occupation.get("settlementType"),
            "occupationMiddleCategoryCount": census_occupation.get("summary", {}).get("occupationMiddleCategoryCount", 0),
            "cityEmployed": census_occupation.get("summary", {}).get("cityEmployed", 0),
            "maleEmployed": census_occupation.get("summary", {}).get("maleEmployed", 0),
            "femaleEmployed": census_occupation.get("summary", {}).get("femaleEmployed", 0),
            "occupationSexCellCount": len(occupation_sex_cells),
            "estimatedOccupationSexAgeCellCount": len(estimated_age_cells),
            "officialAgeDimensionAvailable": False,
            "ageEstimationBasis": "4-6a 提供职业中类 x 性别的官方计数；年龄拆分用 LBS 粗职业代理的 job x gender x age_group 分布估计。",
            "availableLbsProxyJobCount": len(available_jobs),
            "availableLbsProxyJobs": sorted(available_jobs),
            "topOfficialOccupationCategories": census_occupation.get("summary", {}).get("topOccupationCategories", []),
            "industryAgeReferenceTableCount": census_industry_age.get("summary", {}).get("availableTableCount", 0),
        },
        "modelNotes": [
            "4-6a 是七普口径下的城市就业人口：职业中类 x 性别 x 地区。它能给职业中类和性别的官方计数，但不含年龄维度。",
            "4-5a/b/c 是行业 x 年龄 x 性别表，可作为年龄结构参照；它们不是职业中类表，因此不直接用于声明某一职业中类的官方年龄结构。",
            "estimatedAgeCells 是模型估计层：先用 4-6a 的职业中类 x 性别官方人数定总量，再用 LBS 粗职业代理的年龄分布拆到 age_group。",
            "lbsProxyJobs 只表示用于年龄和行为节律参考的 LBS 粗职业代理，不表示 LBS 直接观测到了该七普职业中类。",
        ],
        "occupationCategories": categories,
        "occupationSexCells": occupation_sex_cells,
        "estimatedAgeCells": estimated_age_cells,
        "districtTotals": census_occupation.get("districtTotals", []),
        "industryAgeReference": census_industry_age,
    }


def contains_any(series: pd.Series, keywords: list[str]) -> pd.Series:
    pattern = "|".join(re.escape(keyword) for keyword in keywords)
    return series.fillna("").astype(str).str.contains(pattern, regex=True)


def estimate_share(population: pd.DataFrame, mask: pd.Series, fallback: float) -> float:
    if population.empty:
        return fallback
    share = 100 * float(mask.fillna(False).sum()) / len(population)
    if math.isclose(share, 0.0):
        return fallback
    return round(share, 1)


def numeric_series(population: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(population.get(column, pd.Series(dtype="float")), errors="coerce").fillna(0)


def quantile_or_default(series: pd.Series, q: float, default: float) -> float:
    if series.empty:
        return default
    value = float(series.quantile(q))
    if math.isnan(value):
        return default
    return value


def persona_population_masks(population: pd.DataFrame) -> dict[str, pd.Series]:
    job = population.get("job", pd.Series(dtype="object"))
    income = population.get("income_price_between", pd.Series(dtype="object"))
    age = population.get("age_midpoint", pd.Series(dtype="float"))
    kids = population.get("kids_stage", pd.Series(dtype="object"))
    subway_workday = numeric_series(population, "subway_workday_times")
    subway_total = numeric_series(population, "subway_times")
    have_car = numeric_series(population, "have_car")
    delivery = numeric_series(population, "is_deliveryman")
    driver = numeric_series(population, "is_driver")
    airport = numeric_series(population, "airport_times")
    railway = numeric_series(population, "railway_times")

    age_20_29 = age.between(20, 29, inclusive="both")
    age_22_29 = age.between(22, 29, inclusive="both")
    age_25_34 = age.between(25, 34, inclusive="both")
    age_25_44 = age.between(25, 44, inclusive="both")
    age_30_44 = age.between(30, 44, inclusive="both")
    age_35_44 = age.between(35, 44, inclusive="both")
    age_35_49 = age.between(35, 49, inclusive="both")
    age_45_59 = age.between(45, 59, inclusive="both")
    age_60_69 = age.between(60, 69, inclusive="both")
    age_60_74 = age.between(60, 74, inclusive="both")

    subway_heavy_threshold = max(1.0, quantile_or_default(subway_workday, 0.6, 1.0))
    travel_heavy_threshold = max(1.0, quantile_or_default(airport + railway, 0.75, 1.0))

    subway_heavy = subway_workday.ge(subway_heavy_threshold) | subway_total.ge(max(4.0, subway_heavy_threshold * 2))
    car_owner = have_car.gt(0)
    travel_heavy = (airport + railway).ge(travel_heavy_threshold)

    white_collar_mask = contains_any(job, ["白领", "办公", "金融", "互联网", "商务"])
    freelancer_mask = contains_any(job, ["自由职业", "个体", "创意", "自媒体"])
    government_mask = contains_any(job, ["政府", "公务"])
    education_mask = contains_any(job, ["教育", "教师", "培训"])
    healthcare_mask = contains_any(job, ["医院", "医疗", "护士", "医生"])
    restaurant_mask = contains_any(job, ["餐饮"])
    retail_mask = contains_any(job, ["购物", "零售", "商场"])
    hotel_tourism_mask = contains_any(job, ["酒店", "旅游"])
    entertainment_mask = contains_any(job, ["娱乐", "夜场", "酒吧"])
    scenic_cultural_mask = contains_any(job, ["景区", "文化", "展馆", "博物馆"])
    service_mask = restaurant_mask | retail_mask | hotel_tourism_mask | entertainment_mask | scenic_cultural_mask | contains_any(job, ["服务"])
    logistics_mask = contains_any(job, ["物流", "仓储", "快递"])
    factory_mask = contains_any(job, ["工厂", "蓝领", "制造"])
    delivery_only_mask = delivery.gt(0) | contains_any(job, ["配送", "外卖"])
    driver_only_mask = driver.gt(0) | contains_any(job, ["司机", "网约车", "出租"])
    student_mask = age.le(24) | contains_any(job, ["大学生", "学生", "研究生", "实习"])
    retired_mask = age.ge(60) | contains_any(job, ["退休"])
    parent_mask = age_35_49 & kids.notna()

    high_income_mask = contains_any(income, ["15K", "20K", "30K", "40K", "50K", "以上"])
    mid_income_mask = contains_any(income, ["6K-8K", "8K-10K", "10K-15K", "4.5K-6K"])
    low_income_mask = contains_any(income, ["2K", "3K-4.5K", "4.5K-6K"])

    return {
        "young-metro-white-collar": white_collar_mask & age_25_34 & subway_heavy,
        "young-premium-white-collar": white_collar_mask & age_25_34 & high_income_mask,
        "senior-stable-white-collar": white_collar_mask & age_35_44 & mid_income_mask,
        "creative-freelancer": freelancer_mask & age.between(25, 39, inclusive="both"),
        "government-staff": government_mask & age_25_44,
        "education-worker": education_mask & age_25_44,
        "healthcare-worker": healthcare_mask & age_25_44,
        "high-income-mobile-professional": high_income_mask & white_collar_mask & travel_heavy,
        "mid-career-parent": parent_mask & white_collar_mask,
        "suburban-car-parent": parent_mask & car_owner,
        "dual-anchor-school-parent": kids.notna() & age_30_44 & subway_heavy,
        "flexible-caregiver": kids.notna() & age.between(28, 49, inclusive="both") & (freelancer_mask | service_mask | low_income_mask),
        "sandwich-generation-caregiver": age_45_59 & (kids.notna() | car_owner) & ~retired_mask,
        "shift-service-worker": service_mask & age.between(20, 39, inclusive="both"),
        "restaurant-late-shift": restaurant_mask & age.between(20, 39, inclusive="both"),
        "retail-clerk": retail_mask & age.between(20, 44, inclusive="both"),
        "hotel-tourism-worker": hotel_tourism_mask & age.between(20, 44, inclusive="both"),
        "nightlife-entertainment-worker": entertainment_mask & age.between(20, 39, inclusive="both"),
        "scenic-cultural-worker": scenic_cultural_mask & age.between(20, 49, inclusive="both"),
        "factory-logistics-worker": factory_mask & age.between(25, 54, inclusive="both"),
        "warehouse-early-shift": logistics_mask & age.between(25, 54, inclusive="both"),
        "industrial-park-commuter": (factory_mask | logistics_mask) & age.between(25, 54, inclusive="both") & car_owner,
        "delivery-rider": delivery_only_mask & age.between(20, 49, inclusive="both"),
        "ridehailing-driver": driver_only_mask & age.between(25, 54, inclusive="both"),
        "student-youth": student_mask & age.le(22),
        "graduate-intern-youth": age_22_29 & (student_mask | (white_collar_mask & low_income_mask)),
        "social-exploring-youth": age_20_29 & subway_heavy & ~student_mask & ~kids.notna(),
        "retired-local": retired_mask & age_60_69,
        "low-speed-senior": retired_mask & age.ge(70),
        "active-senior-caregiver": retired_mask & age_60_74 & subway_heavy,
    }


def persona_uuid_sets(population: pd.DataFrame, masks: dict[str, pd.Series]) -> dict[str, set[str]]:
    if "uuid" not in population.columns:
        return {persona_id: set() for persona_id in masks}
    uuid_series = population["uuid"].dropna().astype(str)
    return {
        persona_id: set(population.loc[mask.fillna(False), "uuid"].dropna().astype(str))
        for persona_id, mask in masks.items()
        if not uuid_series.empty
    }


def read_population(lbs_root: Path, max_rows: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = lbs_root / "LBS_pop" / "上海市.csv"
    columns = [
        "uuid",
        "gender",
        "kids_stage",
        "age_group",
        "job",
        "is_deliveryman",
        "is_driver",
        "education_level",
        "income_level",
        "income_price_between",
        "consumption_level",
        "subway_times",
        "subway_workday_times",
        "subway_weekend_times",
        "have_car",
        "airport_times",
        "railway_times",
    ]
    population = pd.read_csv(path, usecols=lambda column: column in columns, nrows=max_rows, low_memory=False)
    gender_series = population.get("gender", pd.Series(dtype="object")).map(normalize_gender_label)
    age_midpoints = population.get("age_group", pd.Series(dtype="object")).map(parse_age_midpoint)
    summary = {
        "source": str(path),
        "sampleRows": int(len(population)),
        "gender": safe_top_counts(gender_series),
        "ageGroup": safe_top_counts(population.get("age_group", pd.Series(dtype="object"))),
        "job": safe_top_counts(population.get("job", pd.Series(dtype="object")), top=10),
        "income": safe_top_counts(population.get("income_price_between", pd.Series(dtype="object")), top=8),
        "medianAgeMidpoint": round(float(age_midpoints.dropna().median()), 1) if age_midpoints.notna().any() else None,
    }
    population["age_midpoint"] = age_midpoints
    population["gender_label"] = gender_series.fillna("未知")
    population["job_label"] = population.get("job", pd.Series(dtype="object")).map(compact_value)
    population["age_label"] = population.get("age_group", pd.Series(dtype="object")).map(compact_value)
    return population, summary


def classify_scene(scene_text: str) -> str:
    for category, keywords in SCENE_RULES:
        if any(keyword in scene_text for keyword in keywords):
            return category
    return "other"


def read_poi_categories(lbs_root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    path = lbs_root / "LBS_poi" / "上海市.csv"
    poi = pd.read_csv(path, usecols=["p_id", "scene_one", "scene_two", "scene_three"], low_memory=False)
    scene_text = (
        poi["scene_one"].fillna("").astype(str)
        + "/"
        + poi["scene_two"].fillna("").astype(str)
        + "/"
        + poi["scene_three"].fillna("").astype(str)
    )
    poi["activity_category"] = scene_text.map(classify_scene)
    categories = dict(zip(poi["p_id"].astype(str), poi["activity_category"], strict=False))
    summary = {
        "source": str(path),
        "poiRows": int(len(poi)),
        "sceneOne": safe_top_counts(poi["scene_one"], top=10),
        "sceneTwo": safe_top_counts(poi["scene_two"], top=10),
        "mappedActivities": safe_top_counts(poi["activity_category"], top=10),
    }
    return categories, summary


def extract_primary_poi(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    match = re.search(r"\d+", text)
    return match.group(0) if match else ""


def choose_row_groups(row_group_count: int, limit: int) -> list[int]:
    if row_group_count <= limit:
        return list(range(row_group_count))
    if limit <= 1:
        return [row_group_count // 2]
    positions = [round(index * (row_group_count - 1) / (limit - 1)) for index in range(limit)]
    return sorted(set(int(position) for position in positions))


def read_stay_samples(
    lbs_root: Path,
    poi_categories: dict[str, str],
    max_row_groups_per_day: int,
    persona_uuids: dict[str, set[str]] | None = None,
    occupation_uuid_to_cell: dict[str, str] | None = None,
) -> dict[str, Any]:
    parquet_dir = lbs_root / "parquet"
    parquet_paths = sorted(parquet_dir.glob("*.parquet"))
    hour_counter: Counter[int] = Counter()
    category_counter: Counter[str] = Counter()
    hour_category_weight: defaultdict[str, float] = defaultdict(float)
    persona_hour_counter: dict[str, Counter[int]] = {persona_id: Counter() for persona_id in (persona_uuids or {})}
    persona_category_counter: dict[str, Counter[str]] = {persona_id: Counter() for persona_id in (persona_uuids or {})}
    occupation_hour_counter: dict[str, Counter[int]] = defaultdict(Counter)
    occupation_category_counter: dict[str, Counter[str]] = defaultdict(Counter)
    total_rows = 0
    sampled_row_groups: list[dict[str, Any]] = []

    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        row_groups = choose_row_groups(parquet_file.num_row_groups, max_row_groups_per_day)
        sampled_row_groups.append(
            {"file": parquet_path.name, "rowGroups": row_groups, "totalRowGroups": parquet_file.num_row_groups}
        )
        for row_group_index in row_groups:
            table = parquet_file.read_row_group(
                row_group_index,
                columns=["uuid", "start_time", "stay_duration", "p_id_series"],
            )
            frame = table.to_pandas()
            total_rows += int(len(frame))
            timestamp = pd.to_datetime(frame["start_time"], unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
            frame["hour"] = timestamp.dt.hour
            frame["poi_id"] = frame["p_id_series"].map(extract_primary_poi)
            frame["activity_category"] = frame["poi_id"].map(poi_categories).fillna("other")
            frame["duration_hours"] = (frame["stay_duration"].clip(lower=60, upper=21_600) / 3600).fillna(0)
            hour_counter.update(frame["hour"].value_counts().to_dict())
            category_counter.update(frame["activity_category"].value_counts().to_dict())
            grouped = frame.groupby(["hour", "activity_category"], dropna=False)["duration_hours"].sum()
            for (hour, category), weight in grouped.items():
                hour_category_weight[f"{int(hour):02d}:{category}"] += float(weight)
            if persona_uuids:
                uuid_series = frame["uuid"].astype(str)
                for persona_id, uuid_set in persona_uuids.items():
                    if not uuid_set:
                        continue
                    matched = uuid_series.isin(uuid_set)
                    if not bool(matched.any()):
                        continue
                    persona_hour_counter[persona_id].update(frame.loc[matched, "hour"].value_counts().to_dict())
                    persona_category_counter[persona_id].update(
                        frame.loc[matched, "activity_category"].value_counts().to_dict()
                    )
            if occupation_uuid_to_cell:
                frame["occupationCell"] = frame["uuid"].astype(str).map(occupation_uuid_to_cell)
                matched_frame = frame.dropna(subset=["occupationCell"])
                if not matched_frame.empty:
                    grouped_hours = matched_frame.groupby(["occupationCell", "hour"], dropna=False).size()
                    for (cell_id, hour), count in grouped_hours.items():
                        occupation_hour_counter[str(cell_id)].update({int(hour): int(count)})
                    grouped_categories = matched_frame.groupby(["occupationCell", "activity_category"], dropna=False).size()
                    for (cell_id, category), count in grouped_categories.items():
                        occupation_category_counter[str(cell_id)].update({str(category): int(count)})

    peak_hours = [hour for hour, _count in hour_counter.most_common(4)]
    hourly_total = {f"{hour:02d}": int(hour_counter.get(hour, 0)) for hour in range(24)}
    category_total = dict(category_counter.most_common())
    persona_samples = {}
    for persona_id in sorted(persona_hour_counter):
        counter = persona_hour_counter[persona_id]
        persona_peak_hours = [hour for hour, _count in counter.most_common(4)]
        persona_samples[persona_id] = {
            "matchedRows": int(sum(counter.values())),
            "hourlyStarts": {f"{hour:02d}": int(counter.get(hour, 0)) for hour in range(24)},
            "peakStartHours": sorted(persona_peak_hours),
            "activityStarts": dict(persona_category_counter[persona_id].most_common()),
        }
    occupation_cell_samples = {}
    for cell_id in sorted(occupation_hour_counter):
        counter = occupation_hour_counter[cell_id]
        peak_hours = [hour for hour, _count in counter.most_common(4)]
        occupation_cell_samples[cell_id] = {
            "matchedRows": int(sum(counter.values())),
            "hourlyStarts": {f"{hour:02d}": int(counter.get(hour, 0)) for hour in range(24)},
            "peakStartHours": sorted(peak_hours),
            "activityStarts": dict(occupation_category_counter[cell_id].most_common()),
        }
    hour_category_share: dict[str, dict[str, float]] = {}
    for hour in range(24):
        hour_key = f"{hour:02d}"
        weights = {
            category: hour_category_weight.get(f"{hour:02d}:{category}", 0.0)
            for category in ["home", "commute", "work", "dining", "leisure", "study", "errands", "other"]
        }
        total_weight = sum(weights.values())
        if total_weight <= 0:
            hour_category_share[hour_key] = {category: 0.0 for category in weights}
        else:
            hour_category_share[hour_key] = {
                category: round(weight / total_weight, 4) for category, weight in weights.items()
            }

    return {
        "source": str(parquet_dir),
        "days": [path.name.replace(".parquet", "") for path in parquet_paths],
        "sampledRows": total_rows,
        "sampledRowGroups": sampled_row_groups,
        "hourlyStarts": hourly_total,
        "peakStartHours": sorted(peak_hours),
        "activityStarts": category_total,
        "hourActivityShare": hour_category_share,
        "personaSamples": persona_samples,
        "occupationCellSamples": occupation_cell_samples,
    }


def build_hour(hour: int, dominant: str, secondary: list[tuple[str, int]] | None = None) -> dict[str, Any]:
    shares = {activity: 0 for activity in ACTIVITY_ORDER}
    secondary = secondary or []
    secondary_total = sum(value for _activity, value in secondary)
    shares[dominant] = max(0, 100 - secondary_total)
    for activity, value in secondary:
        shares[activity] += value
    mobility = min(100, shares["commute"] * 0.9 + shares["mobile_work"] * 0.8 + shares["errands"] * 0.35 + shares["leisure"] * 0.25)
    sociality = min(100, shares["work"] * 0.35 + shares["study"] * 0.45 + shares["leisure"] * 0.75 + shares["dining"] * 0.55 + shares["care"] * 0.4)
    return {
        "hour": hour,
        "dominant": dominant,
        "dominantLabel": ACTIVITY_LABELS[dominant],
        "shares": shares,
        "mobility": round(mobility, 1),
        "sociality": round(sociality, 1),
    }


def schedule_from_pattern(pattern: list[tuple[str, list[tuple[str, int]] | None]]) -> list[dict[str, Any]]:
    if len(pattern) != 24:
        raise ValueError("A persona pattern must contain 24 hourly entries.")
    return [build_hour(hour, dominant, secondary) for hour, (dominant, secondary) in enumerate(pattern)]


def fill(hours: range, dominant: str, secondary: list[tuple[str, int]] | None = None) -> list[tuple[int, str, list[tuple[str, int]] | None]]:
    return [(hour, dominant, secondary) for hour in hours]


def make_pattern(entries: list[tuple[int, str, list[tuple[str, int]] | None]]) -> list[tuple[str, list[tuple[str, int]] | None]]:
    pattern: list[tuple[str, list[tuple[str, int]] | None]] = [("rest", [("home", 10)]) for _hour in range(24)]
    for hour, dominant, secondary in entries:
        pattern[hour] = (dominant, secondary)
    return pattern


def activity_totals(schedule: list[dict[str, Any]]) -> dict[str, float]:
    totals = {activity: 0.0 for activity in ACTIVITY_ORDER}
    for hour in schedule:
        for activity, share in hour["shares"].items():
            totals[activity] += share / 100
    return {activity: round(value, 2) for activity, value in totals.items() if value > 0.05}


def normalize_hourly_values(values: dict[str, float] | dict[str, int]) -> dict[str, int]:
    numeric = {f"{hour:02d}": float(values.get(f"{hour:02d}", 0)) for hour in range(24)}
    max_value = max(numeric.values()) if numeric else 0
    if max_value <= 0:
        return {f"{hour:02d}": 0 for hour in range(24)}
    return {hour: int(round(value / max_value * 100)) for hour, value in numeric.items()}


def schedule_intensity_curve(schedule: list[dict[str, Any]]) -> dict[str, int]:
    raw: dict[str, float] = {}
    for hour_data in schedule:
        shares = hour_data["shares"]
        away_from_rest = 100 - shares.get("rest", 0) * 0.85 - shares.get("home", 0) * 0.35
        purposeful_activity = (
            shares.get("work", 0) * 0.5
            + shares.get("study", 0) * 0.45
            + shares.get("mobile_work", 0) * 0.75
            + shares.get("care", 0) * 0.45
            + shares.get("errands", 0) * 0.4
            + shares.get("leisure", 0) * 0.35
            + shares.get("dining", 0) * 0.35
        )
        raw[f"{hour_data['hour']:02d}"] = max(0, away_from_rest * 0.55 + hour_data["mobility"] * 0.35 + purposeful_activity * 0.1)
    return normalize_hourly_values(raw)


def blend_hourly_curves(primary: dict[str, int], secondary: dict[str, int], secondary_weight: float) -> dict[str, int]:
    primary_weight = 1 - secondary_weight
    blended = {
        f"{hour:02d}": int(round(primary.get(f"{hour:02d}", 0) * primary_weight + secondary.get(f"{hour:02d}", 0) * secondary_weight))
        for hour in range(24)
    }
    return normalize_hourly_values(blended)


def peak_hours_from_curve(curve: dict[str, int], count: int = 4) -> list[int]:
    ranked = sorted(((int(hour), value) for hour, value in curve.items()), key=lambda item: (-item[1], item[0]))
    return sorted(hour for hour, _value in ranked[:count])


def rhythm_calibration_for(persona: dict[str, Any], stay_summary: dict[str, Any]) -> dict[str, Any]:
    modeled_curve = schedule_intensity_curve(persona["schedule"])
    sample = stay_summary.get("personaSamples", {}).get(persona["id"], {})
    matched_rows = int(sample.get("matchedRows", 0) or 0)
    if matched_rows >= 500:
        observed_curve = normalize_hourly_values(sample.get("hourlyStarts", {}))
        hourly_intensity = blend_hourly_curves(modeled_curve, observed_curve, secondary_weight=0.25)
        source = "matched_lbs_blended"
        source_label = f"画像日程曲线 + LBS同类uuid匹配样本校准（匹配停留 {matched_rows:,} 条）"
    else:
        observed_curve = normalize_hourly_values(stay_summary.get("hourlyStarts", {}))
        hourly_intensity = modeled_curve
        source = "modeled_persona_curve"
        source_label = "画像日程曲线（当前抽样中同类uuid匹配不足，全城LBS曲线只作背景基线）"
    return {
        "source": source,
        "sourceLabel": source_label,
        "matchedRows": matched_rows,
        "hourlyIntensity": hourly_intensity,
        "observedReference": observed_curve,
        "peakHours": peak_hours_from_curve(hourly_intensity),
    }


def build_schedule(entries: list[tuple[int, str, list[tuple[str, int]] | None]]) -> list[dict[str, Any]]:
    return schedule_from_pattern(make_pattern(entries))


def clamp_score(value: float) -> int:
    return max(0, min(100, int(round(value))))


def metrics_from_schedule(
    schedule: list[dict[str, Any]],
    income_tier: str,
    *,
    regularity_bias: int = 0,
    commute_bias: int = 0,
    consumption_bias: int = 0,
    community_bias: int = 0,
    convergence_bias: int = 0,
) -> dict[str, int]:
    totals = activity_totals(schedule)
    transitions = sum(1 for idx in range(1, len(schedule)) if schedule[idx]["dominant"] != schedule[idx - 1]["dominant"])
    work_like = totals.get("work", 0) + totals.get("study", 0) + totals.get("care", 0)
    regularity = clamp_score(92 - max(0, transitions - 5) * 6 + min(8, work_like * 1.6) + regularity_bias)
    commute_pressure = clamp_score(
        totals.get("commute", 0) * 23 + totals.get("mobile_work", 0) * 11 + commute_bias
    )
    consumption_base = {"low": 34, "mid": 54, "high": 76}[income_tier]
    consumption = clamp_score(
        consumption_base + totals.get("dining", 0) * 5 + totals.get("leisure", 0) * 4 + consumption_bias
    )
    community = clamp_score(
        22
        + totals.get("home", 0) * 5
        + totals.get("care", 0) * 7
        + totals.get("errands", 0) * 5
        + totals.get("leisure", 0) * 3
        - (totals.get("commute", 0) + totals.get("mobile_work", 0)) * 1.5
        + community_bias
    )
    convergence = clamp_score(
        18
        + regularity * 0.34
        + community * 0.26
        + min(100, (work_like + totals.get("mobile_work", 0)) * 10) * 0.12
        + (100 - abs(commute_pressure - 50)) * 0.1
        + convergence_bias
    )
    return {
        "规律性": regularity,
        "通勤压力": commute_pressure,
        "消费弹性": consumption,
        "社区黏性": community,
        "共同价值收敛": convergence,
    }


def schedule_young_metro_white_collar() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 7), "rest", [("home", 10)])
        + fill(range(7, 9), "commute", [("dining", 10)])
        + fill(range(9, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 25), ("leisure", 10)])]
        + fill(range(13, 18), "work", [("dining", 5)])
        + [(18, "commute", [("leisure", 20)]), (19, "dining", [("leisure", 30)]), (20, "leisure", [("dining", 15)]), (21, "home", [("leisure", 20)]), (22, "home", [("rest", 35)]), (23, "rest", [("home", 15)])]
    )


def schedule_young_premium_white_collar() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 7), "rest", [("home", 10)])
        + [(7, "home", [("dining", 20)]), (8, "commute", [("work", 15)])]
        + fill(range(9, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 20), ("leisure", 15)])]
        + fill(range(13, 19), "work", [("dining", 5)])
        + [(19, "dining", [("leisure", 25)]), (20, "leisure", [("dining", 20)]), (21, "leisure", [("home", 25)]), (22, "home", [("rest", 30)]), (23, "rest", [("home", 15)])]
    )


def schedule_senior_stable_white_collar() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("dining", 15)]), (7, "commute", [("work", 15)])]
        + fill(range(8, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 30)])]
        + fill(range(13, 17), "work", [("dining", 5)])
        + [(17, "commute", [("home", 20)]), (18, "dining", [("home", 25)]), (19, "home", [("leisure", 15)]), (20, "home", [("leisure", 10)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_creative_freelancer() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 8), "rest", [("home", 10)])
        + [(8, "home", [("dining", 20)]), (9, "errands", [("leisure", 20)]), (10, "work", [("home", 20)]), (11, "work", [("leisure", 10)]), (12, "dining", [("work", 20), ("leisure", 20)])]
        + [(13, "work", [("home", 20)]), (14, "work", [("leisure", 15)]), (15, "errands", [("work", 20)]), (16, "work", [("leisure", 15)]), (17, "leisure", [("work", 20)]), (18, "dining", [("leisure", 30)]), (19, "leisure", [("dining", 20)]), (20, "leisure", [("home", 20)]), (21, "home", [("leisure", 20)]), (22, "home", [("rest", 30)]), (23, "rest", [("home", 15)])]
    )


def schedule_government_staff() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("dining", 15)]), (7, "commute", [("work", 15)])]
        + fill(range(8, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 30)])]
        + fill(range(13, 17), "work", [("dining", 5)])
        + [(17, "commute", [("errands", 10)]), (18, "home", [("dining", 20)]), (19, "home", [("care", 15)]), (20, "home", [("leisure", 10)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_education_worker() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("care", 15)]), (7, "commute", [("study", 20)])]
        + fill(range(8, 12), "work", [("study", 10)])
        + [(12, "dining", [("work", 30)])]
        + [(13, "work", [("study", 10)]), (14, "work", [("study", 15)]), (15, "study", [("work", 25)]), (16, "study", [("care", 10)]), (17, "commute", [("care", 20)]), (18, "care", [("dining", 20)]), (19, "home", [("study", 20)]), (20, "study", [("home", 20)]), (21, "home", [("rest", 20)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_healthcare_worker() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 5), "rest", [("home", 10)])
        + [(5, "home", [("dining", 15)]), (6, "commute", [("work", 15)])]
        + fill(range(7, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 25)])]
        + fill(range(13, 16), "work", [("care", 5)])
        + [(16, "errands", [("commute", 20)]), (17, "home", [("rest", 20)]), (18, "dining", [("home", 30)]), (19, "leisure", [("home", 20)]), (20, "home", [("care", 15)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_business_mobile() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("work", 15)]), (7, "commute", [("work", 20)]), (8, "work", [("commute", 20)]), (9, "work", [("commute", 10)]), (10, "commute", [("work", 35)]), (11, "work", [("dining", 15)]), (12, "dining", [("work", 30)]), (13, "commute", [("work", 35)]), (14, "work", [("commute", 20)]), (15, "work", [("commute", 15)]), (16, "commute", [("work", 30)]), (17, "work", [("commute", 20)]), (18, "commute", [("dining", 20)]), (19, "dining", [("leisure", 25), ("work", 15)]), (20, "leisure", [("work", 20)]), (21, "commute", [("leisure", 20)]), (22, "home", [("work", 20)]), (23, "rest", [("home", 15)])]
    )


def schedule_parent_standard() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "care", [("home", 25)]), (7, "care", [("commute", 25)]), (8, "commute", [("care", 25)])]
        + fill(range(9, 12), "work", [("care", 5)])
        + [(12, "dining", [("errands", 15), ("work", 20)])]
        + fill(range(13, 18), "work", [("care", 5)])
        + [(18, "commute", [("care", 25)]), (19, "care", [("dining", 20), ("errands", 15)]), (20, "care", [("home", 30)]), (21, "home", [("care", 25)]), (22, "home", [("rest", 35)]), (23, "rest", [("home", 15)])]
    )


def schedule_suburban_car_parent() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 5), "rest", [("home", 10)])
        + [(5, "care", [("home", 25)]), (6, "commute", [("care", 20)]), (7, "commute", [("work", 20)])]
        + fill(range(8, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 25), ("errands", 10)])]
        + fill(range(13, 18), "work", [("care", 5)])
        + [(18, "commute", [("care", 25)]), (19, "care", [("errands", 20)]), (20, "home", [("care", 25)]), (21, "home", [("dining", 15)]), (22, "home", [("rest", 30)]), (23, "rest", [("home", 15)])]
    )


def schedule_dual_anchor_parent() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "care", [("home", 25)]), (7, "commute", [("care", 30)]), (8, "commute", [("work", 20)])]
        + fill(range(9, 12), "work", [("care", 5)])
        + [(12, "dining", [("work", 20), ("care", 10)])]
        + fill(range(13, 17), "work", [("care", 5)])
        + [(17, "commute", [("care", 25)]), (18, "care", [("errands", 20)]), (19, "care", [("home", 30)]), (20, "home", [("study", 15)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_flexible_caregiver() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 15)])
        + [(6, "care", [("home", 25)]), (7, "care", [("errands", 20)]), (8, "home", [("care", 25)]), (9, "errands", [("care", 20)]), (10, "work", [("home", 25)]), (11, "work", [("care", 20)]), (12, "dining", [("home", 30)]), (13, "care", [("work", 20)]), (14, "care", [("home", 25)]), (15, "errands", [("care", 20)]), (16, "care", [("errands", 20)]), (17, "dining", [("care", 20)]), (18, "home", [("care", 25)]), (19, "home", [("leisure", 20)]), (20, "home", [("care", 20)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_sandwich_caregiver() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 5), "rest", [("home", 15)])
        + [(5, "care", [("home", 25)]), (6, "care", [("commute", 20)]), (7, "commute", [("care", 20)]), (8, "work", [("commute", 20)]), (9, "work", [("care", 10)]), (10, "work", [("care", 10)]), (11, "errands", [("work", 20)]), (12, "dining", [("care", 20)]), (13, "work", [("care", 10)]), (14, "work", [("care", 10)]), (15, "care", [("errands", 20)]), (16, "care", [("home", 20)]), (17, "commute", [("care", 20)]), (18, "care", [("dining", 20)]), (19, "care", [("home", 25)]), (20, "home", [("care", 20)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_shift_service() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 2), "commute", [("work", 25)])
        + fill(range(2, 9), "rest", [("home", 10)])
        + [(9, "home", [("errands", 20)]), (10, "errands", [("dining", 15)]), (11, "commute", [("dining", 15)])]
        + fill(range(12, 17), "work", [("dining", 8)])
        + [(17, "dining", [("work", 30)])]
        + fill(range(18, 22), "work", [("leisure", 8)])
        + [(22, "commute", [("dining", 20)]), (23, "home", [("rest", 25)])]
    )


def schedule_restaurant_late() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 3), "work", [("dining", 20)])
        + fill(range(3, 10), "rest", [("home", 10)])
        + [(10, "home", [("dining", 20)]), (11, "work", [("dining", 20)]), (12, "work", [("dining", 35)]), (13, "work", [("dining", 20)]), (14, "home", [("rest", 25)]), (15, "errands", [("home", 20)]), (16, "commute", [("work", 20)]), (17, "work", [("dining", 20)]), (18, "work", [("dining", 35)]), (19, "work", [("dining", 30)]), (20, "work", [("dining", 20)]), (21, "work", [("leisure", 10)]), (22, "commute", [("dining", 20)]), (23, "home", [("rest", 25)])]
    )


def schedule_retail_clerk() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 7), "rest", [("home", 10)])
        + [(7, "home", [("dining", 15)]), (8, "errands", [("commute", 15)]), (9, "commute", [("work", 20)]), (10, "work", [("errands", 10)]), (11, "work", [("errands", 10)]), (12, "dining", [("work", 30)]), (13, "work", [("errands", 10)]), (14, "work", [("errands", 10)]), (15, "work", [("dining", 5)]), (16, "work", [("dining", 5)]), (17, "work", [("leisure", 10)]), (18, "work", [("leisure", 10)]), (19, "commute", [("dining", 20)]), (20, "dining", [("home", 25)]), (21, "home", [("leisure", 20)]), (22, "home", [("rest", 30)]), (23, "rest", [("home", 15)])]
    )


def schedule_hotel_tourism() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 5), "rest", [("home", 10)])
        + [(5, "home", [("dining", 15)]), (6, "commute", [("work", 15)])]
        + fill(range(7, 12), "work", [("leisure", 5)])
        + [(12, "dining", [("work", 25)]), (13, "work", [("leisure", 5)]), (14, "work", [("leisure", 10)]), (15, "work", [("commute", 10)]), (16, "work", [("leisure", 10)]), (17, "commute", [("dining", 20)]), (18, "dining", [("leisure", 20)]), (19, "leisure", [("home", 25)]), (20, "home", [("rest", 25)]), (21, "home", [("rest", 20)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_nightlife_worker() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 2), "work", [("leisure", 15)])
        + fill(range(2, 10), "rest", [("home", 10)])
        + [(10, "home", [("dining", 15)]), (11, "errands", [("home", 20)]), (12, "rest", [("home", 20)]), (13, "rest", [("home", 15)]), (14, "leisure", [("errands", 20)]), (15, "dining", [("leisure", 20)]), (16, "commute", [("work", 20)]), (17, "work", [("leisure", 10)]), (18, "work", [("leisure", 15)]), (19, "work", [("dining", 20)]), (20, "work", [("leisure", 15)]), (21, "work", [("dining", 15)]), (22, "work", [("leisure", 15)]), (23, "work", [("dining", 10)])]
    )


def schedule_scenic_cultural() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("dining", 15)]), (7, "commute", [("work", 15)]), (8, "work", [("leisure", 10)]), (9, "work", [("leisure", 10)]), (10, "work", [("study", 10)]), (11, "work", [("leisure", 10)]), (12, "dining", [("work", 25)]), (13, "work", [("study", 10)]), (14, "work", [("leisure", 10)]), (15, "work", [("leisure", 15)]), (16, "leisure", [("work", 20)]), (17, "commute", [("dining", 20)]), (18, "leisure", [("dining", 25)]), (19, "home", [("leisure", 20)]), (20, "home", [("study", 15)]), (21, "home", [("rest", 20)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_factory_standard() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 5), "rest", [("home", 10)])
        + [(5, "home", [("dining", 15)]), (6, "commute", [("dining", 10)]), (7, "work", [("commute", 20)])]
        + fill(range(8, 12), "work", [("dining", 5)])
        + [(12, "dining", [("work", 30)])]
        + fill(range(13, 17), "work", [("dining", 5)])
        + [(17, "commute", [("errands", 10)]), (18, "dining", [("home", 25)]), (19, "home", [("leisure", 20)]), (20, "leisure", [("home", 30)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_warehouse_early() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 4), "rest", [("home", 10)])
        + [(4, "home", [("dining", 15)]), (5, "commute", [("work", 20)])]
        + fill(range(6, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 30)]), (13, "work", [("dining", 5)]), (14, "commute", [("home", 20)]), (15, "errands", [("home", 20)]), (16, "home", [("rest", 25)]), (17, "home", [("leisure", 15)]), (18, "dining", [("home", 25)]), (19, "home", [("leisure", 15)]), (20, "home", [("rest", 25)]), (21, "rest", [("home", 15)]), (22, "rest", [("home", 10)]), (23, "rest", [("home", 10)])]
    )


def schedule_industrial_park() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 5), "rest", [("home", 10)])
        + [(5, "home", [("dining", 15)]), (6, "commute", [("work", 20)]), (7, "commute", [("work", 15)])]
        + fill(range(8, 12), "work", [("commute", 5)])
        + [(12, "dining", [("work", 30)])]
        + fill(range(13, 18), "work", [("dining", 5)])
        + [(18, "commute", [("home", 20)]), (19, "dining", [("home", 25)]), (20, "home", [("leisure", 15)]), (21, "home", [("rest", 25)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_delivery_rider() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 2), "mobile_work", [("dining", 10)])
        + fill(range(2, 8), "rest", [("home", 10)])
        + [(8, "mobile_work", [("commute", 15)]), (9, "mobile_work", [("errands", 15)]), (10, "mobile_work", [("dining", 10)]), (11, "mobile_work", [("dining", 25)]), (12, "mobile_work", [("dining", 35)]), (13, "mobile_work", [("dining", 20)]), (14, "home", [("rest", 25), ("mobile_work", 20)]), (15, "mobile_work", [("errands", 15)]), (16, "mobile_work", [("commute", 15)]), (17, "mobile_work", [("dining", 20)]), (18, "mobile_work", [("dining", 35)]), (19, "mobile_work", [("dining", 30)]), (20, "mobile_work", [("leisure", 15)]), (21, "mobile_work", [("dining", 15)]), (22, "home", [("dining", 20)]), (23, "rest", [("home", 20)])]
    )


def schedule_ridehailing_driver() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("dining", 15)]), (7, "mobile_work", [("commute", 15)]), (8, "mobile_work", [("commute", 20)]), (9, "mobile_work", [("errands", 10)]), (10, "mobile_work", [("dining", 10)]), (11, "mobile_work", [("commute", 15)]), (12, "dining", [("home", 25)]), (13, "home", [("rest", 25)]), (14, "mobile_work", [("commute", 15)]), (15, "mobile_work", [("errands", 10)]), (16, "mobile_work", [("commute", 20)]), (17, "mobile_work", [("commute", 20)]), (18, "mobile_work", [("dining", 15)]), (19, "mobile_work", [("dining", 10)]), (20, "mobile_work", [("commute", 15)]), (21, "mobile_work", [("commute", 20)]), (22, "home", [("dining", 20)]), (23, "rest", [("home", 20)])]
    )


def schedule_student_standard() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 7), "rest", [("home", 10)])
        + [(7, "dining", [("commute", 20)]), (8, "commute", [("study", 25)])]
        + fill(range(9, 12), "study", [("leisure", 5)])
        + [(12, "dining", [("leisure", 20), ("study", 15)])]
        + fill(range(13, 17), "study", [("leisure", 5)])
        + [(17, "leisure", [("study", 25)]), (18, "dining", [("leisure", 30)]), (19, "leisure", [("study", 20)]), (20, "study", [("leisure", 20)]), (21, "home", [("study", 25)]), (22, "home", [("leisure", 20)]), (23, "rest", [("home", 15)])]
    )


def schedule_graduate_intern() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 7), "rest", [("home", 10)])
        + [(7, "commute", [("dining", 15)]), (8, "commute", [("study", 20)]), (9, "work", [("study", 20)]), (10, "work", [("study", 15)]), (11, "work", [("study", 15)]), (12, "dining", [("work", 20), ("study", 15)]), (13, "work", [("study", 15)]), (14, "work", [("study", 15)]), (15, "study", [("work", 20)]), (16, "study", [("work", 15)]), (17, "commute", [("study", 20)]), (18, "dining", [("leisure", 20)]), (19, "study", [("home", 20)]), (20, "study", [("leisure", 15)]), (21, "home", [("study", 20)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_social_youth() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 9), "rest", [("home", 10)])
        + [(9, "home", [("dining", 15)]), (10, "study", [("leisure", 20)]), (11, "study", [("leisure", 20)]), (12, "dining", [("leisure", 30)]), (13, "leisure", [("study", 20)]), (14, "study", [("leisure", 20)]), (15, "leisure", [("study", 15)]), (16, "leisure", [("commute", 15)]), (17, "leisure", [("dining", 20)]), (18, "dining", [("leisure", 35)]), (19, "leisure", [("dining", 25)]), (20, "leisure", [("home", 20)]), (21, "home", [("leisure", 25)]), (22, "home", [("rest", 25)]), (23, "rest", [("home", 15)])]
    )


def schedule_retired_local() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "home", [("leisure", 25)]), (7, "leisure", [("errands", 20)]), (8, "errands", [("leisure", 20)]), (9, "errands", [("dining", 10)]), (10, "home", [("errands", 20)]), (11, "dining", [("home", 30)]), (12, "home", [("rest", 35)]), (13, "rest", [("home", 20)]), (14, "home", [("errands", 20)]), (15, "errands", [("leisure", 20)]), (16, "leisure", [("care", 15)]), (17, "leisure", [("dining", 15)]), (18, "dining", [("home", 35)]), (19, "home", [("leisure", 20)]), (20, "home", [("care", 15)]), (21, "home", [("rest", 30)]), (22, "rest", [("home", 15)]), (23, "rest", [("home", 10)])]
    )


def schedule_low_speed_senior() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 7), "rest", [("home", 10)])
        + [(7, "home", [("dining", 20)]), (8, "errands", [("home", 25)]), (9, "errands", [("leisure", 15)]), (10, "home", [("rest", 25)]), (11, "dining", [("home", 35)]), (12, "rest", [("home", 25)]), (13, "rest", [("home", 20)]), (14, "home", [("care", 15)]), (15, "leisure", [("home", 20)]), (16, "home", [("leisure", 15)]), (17, "dining", [("home", 35)]), (18, "home", [("rest", 25)]), (19, "home", [("rest", 20)]), (20, "rest", [("home", 20)]), (21, "rest", [("home", 15)]), (22, "rest", [("home", 10)]), (23, "rest", [("home", 10)])]
    )


def schedule_active_senior() -> list[dict[str, Any]]:
    return build_schedule(
        fill(range(0, 6), "rest", [("home", 10)])
        + [(6, "care", [("home", 20)]), (7, "care", [("commute", 20)]), (8, "errands", [("care", 20)]), (9, "home", [("errands", 20)]), (10, "leisure", [("errands", 20)]), (11, "dining", [("home", 30)]), (12, "rest", [("home", 25)]), (13, "home", [("care", 15)]), (14, "care", [("home", 20)]), (15, "errands", [("care", 20)]), (16, "care", [("leisure", 15)]), (17, "leisure", [("care", 20)]), (18, "dining", [("home", 30)]), (19, "home", [("care", 20)]), (20, "home", [("rest", 25)]), (21, "rest", [("home", 15)]), (22, "rest", [("home", 10)]), (23, "rest", [("home", 10)])]
    )


def persona_specifications() -> list[dict[str, Any]]:
    return [
        {
            "id": "young-metro-white-collar",
            "title": "青年地铁白领",
            "segment": "高规律地铁通勤",
            "mask_key": "young-metro-white-collar",
            "fallback_share": 4.2,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可，地铁依赖型年轻职场人", "age": "25-34岁", "job": "写字楼白领、互联网/专业服务", "income": "8K-15K为主", "household": "单身或双人家庭", "mobilityMode": "地铁+步行"},
            "rhythmSummary": "早高峰地铁上班，晚高峰返回居住地后轻社交",
            "sharedValues": ["准点效率", "公共交通可靠性", "通勤可预期"],
            "schedule": schedule_young_metro_white_collar(),
            "metric_bias": {"regularity_bias": -2, "community_bias": 4, "convergence_bias": 3},
            "evidence": ["人口表中的 subway_workday_times 支撑地铁高频通勤画像。"],
        },
        {
            "id": "young-premium-white-collar",
            "title": "青年品质白领",
            "segment": "晚间消费型职场人",
            "mask_key": "young-premium-white-collar",
            "fallback_share": 3.0,
            "income_tier": "high",
            "demographics": {"gender": "男女均可，收入与消费能力偏高", "age": "25-34岁", "job": "白领、咨询、金融、互联网岗位", "income": "15K以上", "household": "中心城区租住或品质社区", "mobilityMode": "地铁+网约车"},
            "rhythmSummary": "白天办公，夜间餐饮和社交停留更长",
            "sharedValues": ["品质体验", "时间效率", "体面社交"],
            "schedule": schedule_young_premium_white_collar(),
            "metric_bias": {"consumption_bias": 8, "community_bias": -4, "convergence_bias": 1},
            "evidence": ["高收入段与晚间餐饮/休闲时长结合，可形成品质消费型节律。"],
        },
        {
            "id": "senior-stable-white-collar",
            "title": "资深稳定白领",
            "segment": "稳态办公室节律",
            "mask_key": "senior-stable-white-collar",
            "fallback_share": 3.6,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "35-44岁", "job": "中层白领、行政、专业岗位", "income": "10K-20K", "household": "家庭稳定，工作日节律固定", "mobilityMode": "地铁或私家车"},
            "rhythmSummary": "上班和回家时间稳定，晚间更偏向居家恢复",
            "sharedValues": ["稳定预期", "工作秩序", "低波动生活"],
            "schedule": schedule_senior_stable_white_collar(),
            "metric_bias": {"regularity_bias": 4, "community_bias": 6, "convergence_bias": 4},
            "evidence": ["年龄和中等收入组合更容易形成稳定作息与较早回家。"],
        },
        {
            "id": "creative-freelancer",
            "title": "自由职业创意人",
            "segment": "弹性工作节律",
            "mask_key": "creative-freelancer",
            "fallback_share": 2.8,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "25-39岁", "job": "自由职业、个体创意或内容工作", "income": "波动较大，多在6K-15K", "household": "居家与第三空间混合", "mobilityMode": "步行、骑行、地铁"},
            "rhythmSummary": "上午偏慢启动，中段多次外出，晚间仍有社交或创作",
            "sharedValues": ["灵活自主", "第三空间可用性", "低束缚通勤"],
            "schedule": schedule_creative_freelancer(),
            "metric_bias": {"regularity_bias": -12, "consumption_bias": 4, "community_bias": 2, "convergence_bias": -5},
            "evidence": ["自由职业人群更适合用多中心、碎片化日程刻画。"],
        },
        {
            "id": "government-staff",
            "title": "政务机关职员",
            "segment": "标准化公职节律",
            "mask_key": "government-staff",
            "fallback_share": 1.8,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "25-44岁", "job": "政府机关、公共部门岗位", "income": "8K-15K", "household": "居住与工作都偏稳定", "mobilityMode": "地铁、公交、少量私家车"},
            "rhythmSummary": "上班和下班时间明确，晚间以家庭和社区事务为主",
            "sharedValues": ["制度秩序", "公共服务", "时间边界"],
            "schedule": schedule_government_staff(),
            "metric_bias": {"regularity_bias": 6, "community_bias": 8, "convergence_bias": 5},
            "evidence": ["政府岗位通常拥有明确上下班边界与社区黏性。"],
        },
        {
            "id": "education-worker",
            "title": "教育行业工作者",
            "segment": "教学与备课双节律",
            "mask_key": "education-worker",
            "fallback_share": 1.6,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "25-44岁", "job": "教师、培训、教育行政", "income": "8K-15K", "household": "工作与家庭照护并行", "mobilityMode": "地铁、步行、公交"},
            "rhythmSummary": "白天授课/办公，晚间保留备课与家庭照护时间",
            "sharedValues": ["教育可达性", "秩序感", "家庭协同"],
            "schedule": schedule_education_worker(),
            "metric_bias": {"regularity_bias": 5, "community_bias": 6, "convergence_bias": 4},
            "evidence": ["教育岗位适合同时呈现工作、学习和照护叠加。"],
        },
        {
            "id": "healthcare-worker",
            "title": "医疗行业工作者",
            "segment": "早班高压节律",
            "mask_key": "healthcare-worker",
            "fallback_share": 1.2,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "25-44岁", "job": "医院、诊所、护理岗位", "income": "8K-15K", "household": "恢复性休息需求高", "mobilityMode": "地铁、公交、步行"},
            "rhythmSummary": "清晨上岗，白天高强度工作，下午较早进入恢复期",
            "sharedValues": ["职业责任", "恢复性休息", "公共服务可靠性"],
            "schedule": schedule_healthcare_worker(),
            "metric_bias": {"commute_bias": 8, "community_bias": 4, "convergence_bias": 3},
            "evidence": ["医院相关岗位可体现更早上班和更强恢复需求。"],
        },
        {
            "id": "high-income-mobile-professional",
            "title": "高收入商务流动者",
            "segment": "跨区商务机动",
            "mask_key": "high-income-mobile-professional",
            "fallback_share": 2.8,
            "income_tier": "high",
            "demographics": {"gender": "男女均可，岗位资历较高", "age": "30-49岁", "job": "企业管理、金融商务、专业咨询、跨区客户岗位", "income": "30K以上或高消费等级", "household": "办公/客户地点多中心", "mobilityMode": "地铁商务线、网约车、机场/高铁联动"},
            "rhythmSummary": "办公、会议、客户访问交替，晚间仍有商务社交",
            "sharedValues": ["时间稀缺", "品质服务", "跨区连接效率"],
            "schedule": schedule_business_mobile(),
            "metric_bias": {"consumption_bias": 10, "community_bias": -10, "convergence_bias": -2},
            "evidence": ["airport_times 与 railway_times 可以提示跨区或跨城商务机动。"],
        },
        {
            "id": "mid-career-parent",
            "title": "中年家庭照护型职员",
            "segment": "家庭约束通勤",
            "mask_key": "mid-career-parent",
            "fallback_share": 7.0,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可，家庭决策共同参与", "age": "35-49岁", "job": "稳定白领、教育/行政/专业岗位", "income": "15K-30K", "household": "有学龄子女", "mobilityMode": "地铁、私家车、步行接驳混合"},
            "rhythmSummary": "上班节律稳定，但早晚被接送与家庭照护切分",
            "sharedValues": ["家庭时间", "教育可达性", "社区安全"],
            "schedule": schedule_parent_standard(),
            "metric_bias": {"community_bias": 14, "convergence_bias": 8},
            "evidence": ["人口表的 kids_stage 与通勤字段支撑家庭锚点节律。"],
        },
        {
            "id": "suburban-car-parent",
            "title": "郊区有车家长",
            "segment": "长距离车行家长",
            "mask_key": "suburban-car-parent",
            "fallback_share": 3.8,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "35-49岁", "job": "多为稳定职员或园区工作者", "income": "10K-20K", "household": "子女教育与郊区居住地并行", "mobilityMode": "私家车为主"},
            "rhythmSummary": "出门更早，往返更长，晚上家庭事务更集中",
            "sharedValues": ["低成本换乘", "教育锚点", "家庭效率"],
            "schedule": schedule_suburban_car_parent(),
            "metric_bias": {"commute_bias": 14, "community_bias": 10, "convergence_bias": 6},
            "evidence": ["have_car 与育儿约束组合更适合生成长距离通勤家长画像。"],
        },
        {
            "id": "dual-anchor-school-parent",
            "title": "双锚点接送家长",
            "segment": "学校与单位双锚点",
            "mask_key": "dual-anchor-school-parent",
            "fallback_share": 3.2,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "30-44岁", "job": "需要固定到岗的职场人", "income": "8K-20K", "household": "学校与工作地点共同塑造节律", "mobilityMode": "地铁+步行接送"},
            "rhythmSummary": "早晚都有明显锚点，白天工作块稳定，晚间回归家庭",
            "sharedValues": ["学校可达性", "时间对齐", "稳定日程"],
            "schedule": schedule_dual_anchor_parent(),
            "metric_bias": {"commute_bias": 10, "community_bias": 12, "convergence_bias": 8},
            "evidence": ["地铁高频与学龄家庭约束叠加后可形成双锚点接送型节律。"],
        },
        {
            "id": "flexible-caregiver",
            "title": "弹性照护者",
            "segment": "半工作半照护",
            "mask_key": "flexible-caregiver",
            "fallback_share": 2.6,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "28-49岁", "job": "弹性岗位、服务岗位或自由职业", "income": "4.5K-10K", "household": "照护事务占比较高", "mobilityMode": "步行、公交、地铁短链路"},
            "rhythmSummary": "白天以照护与生活办事为主，中段穿插短时工作",
            "sharedValues": ["家务与照护便利", "低成本可达", "邻里支持"],
            "schedule": schedule_flexible_caregiver(),
            "metric_bias": {"regularity_bias": -4, "community_bias": 16, "convergence_bias": 7},
            "evidence": ["低收入或弹性工作人群更适合呈现碎片化照护型节律。"],
        },
        {
            "id": "sandwich-generation-caregiver",
            "title": "夹心层照护者",
            "segment": "工作与代际照护叠加",
            "mask_key": "sandwich-generation-caregiver",
            "fallback_share": 2.4,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "45-59岁", "job": "稳定工作同时承担家庭照护", "income": "8K-15K", "household": "对子女与长辈双向响应", "mobilityMode": "私家车、公交、地铁混合"},
            "rhythmSummary": "日内多次从工作切换到照护或办事，晚间责任更重",
            "sharedValues": ["家庭责任", "医疗与照护可及", "时间挤压下的效率"],
            "schedule": schedule_sandwich_caregiver(),
            "metric_bias": {"commute_bias": 10, "community_bias": 18, "convergence_bias": 10},
            "evidence": ["45岁以上且仍承担家庭事务的人群更容易出现多次切换的夹心层日程。"],
        },
        {
            "id": "shift-service-worker",
            "title": "轮班服务业从业者",
            "segment": "错峰弹性工作",
            "mask_key": "shift-service-worker",
            "fallback_share": 4.7,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "20-39岁", "job": "餐饮、商场、酒店、服务岗位", "income": "6K-12K", "household": "休息日不固定", "mobilityMode": "地铁、公交、骑行"},
            "rhythmSummary": "午后到夜间工作强，通勤错开传统高峰",
            "sharedValues": ["班次公平", "夜间安全", "收入稳定"],
            "schedule": schedule_shift_service(),
            "metric_bias": {"regularity_bias": -16, "commute_bias": 4, "community_bias": -2, "convergence_bias": -6},
            "evidence": ["POI 场景中餐饮、购物和娱乐点位密集，可刻画服务业晚间客流响应。"],
        },
        {
            "id": "restaurant-late-shift",
            "title": "餐饮晚班员工",
            "segment": "午晚餐双高峰工作",
            "mask_key": "restaurant-late-shift",
            "fallback_share": 2.0,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "20-39岁", "job": "餐饮门店、后厨、外场", "income": "5K-10K", "household": "日程受门店营业时间牵引", "mobilityMode": "地铁、步行、夜间骑行"},
            "rhythmSummary": "午餐和晚餐时段最忙，深夜收工，白天起得更晚",
            "sharedValues": ["高峰收入", "夜间安全", "低摩擦换班"],
            "schedule": schedule_restaurant_late(),
            "metric_bias": {"regularity_bias": -18, "commute_bias": 8, "community_bias": -4, "convergence_bias": -8},
            "evidence": ["餐饮岗位更适合用午晚双高峰叠加的劳动节律呈现。"],
        },
        {
            "id": "retail-clerk",
            "title": "商场零售店员",
            "segment": "全天门店值守",
            "mask_key": "retail-clerk",
            "fallback_share": 1.8,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "20-44岁", "job": "商场、零售、门店销售", "income": "5K-10K", "household": "通勤与营业时间绑定", "mobilityMode": "地铁、公交"},
            "rhythmSummary": "白天到晚间持续在岗，晚间回家较晚",
            "sharedValues": ["客流稳定", "换班公平", "商圈可达性"],
            "schedule": schedule_retail_clerk(),
            "metric_bias": {"regularity_bias": -10, "community_bias": -1, "convergence_bias": -4},
            "evidence": ["购物行业工作人员适合用长营业时段节律刻画。"],
        },
        {
            "id": "hotel-tourism-worker",
            "title": "酒店旅游从业者",
            "segment": "旅游接待节律",
            "mask_key": "hotel-tourism-worker",
            "fallback_share": 1.3,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "20-44岁", "job": "酒店、旅游服务、接待岗位", "income": "6K-12K", "household": "工作受游客节律影响", "mobilityMode": "地铁、公交、步行"},
            "rhythmSummary": "上午启动较早，白天连续服务，傍晚后逐渐转向休闲恢复",
            "sharedValues": ["服务品质", "城市形象", "游客动线效率"],
            "schedule": schedule_hotel_tourism(),
            "metric_bias": {"consumption_bias": 2, "community_bias": 1, "convergence_bias": 0},
            "evidence": ["酒店与旅游服务群体通常对日间游客节律更敏感。"],
        },
        {
            "id": "nightlife-entertainment-worker",
            "title": "夜经济娱乐从业者",
            "segment": "夜间工作核心人群",
            "mask_key": "nightlife-entertainment-worker",
            "fallback_share": 1.0,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "20-39岁", "job": "娱乐、酒吧、夜间演出相关", "income": "6K-12K", "household": "作息显著晚移", "mobilityMode": "夜间网约车、骑行、步行"},
            "rhythmSummary": "晚间工作占主导，凌晨才结束，白天更多恢复和零散外出",
            "sharedValues": ["夜间安全", "人流可达", "营业弹性"],
            "schedule": schedule_nightlife_worker(),
            "metric_bias": {"regularity_bias": -22, "commute_bias": 10, "community_bias": -8, "convergence_bias": -10},
            "evidence": ["娱乐行业工作人员可显式呈现夜间劳动与凌晨归家。"],
        },
        {
            "id": "scenic-cultural-worker",
            "title": "景区文化服务者",
            "segment": "日间游览接待",
            "mask_key": "scenic-cultural-worker",
            "fallback_share": 0.9,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "20-49岁", "job": "景区、文化场馆、展馆服务", "income": "6K-12K", "household": "工作节律受游客高峰影响", "mobilityMode": "地铁、公交、步行"},
            "rhythmSummary": "白天接待高峰明显，晚间更多回到本地生活节律",
            "sharedValues": ["公共文化可及", "游客体验", "步行友好"],
            "schedule": schedule_scenic_cultural(),
            "metric_bias": {"community_bias": 4, "convergence_bias": 1},
            "evidence": ["景区与文化岗位可更强调日间接待与本地恢复的切换。"],
        },
        {
            "id": "factory-logistics-worker",
            "title": "制造物流蓝领",
            "segment": "早班生产节律",
            "mask_key": "factory-logistics-worker",
            "fallback_share": 5.6,
            "income_tier": "low",
            "demographics": {"gender": "男性略多，也包含女性流水线/仓储岗位", "age": "25-54岁", "job": "工厂蓝领、仓储、物流园区岗位", "income": "6K-12K", "household": "通勤距离可能较长", "mobilityMode": "班车、公交、骑行、地铁接驳"},
            "rhythmSummary": "早出早归，工作时间块长，休闲半径较小",
            "sharedValues": ["稳定工时", "低成本通勤", "劳动保障"],
            "schedule": schedule_factory_standard(),
            "metric_bias": {"regularity_bias": 6, "community_bias": 8, "convergence_bias": 5},
            "evidence": ["工厂蓝领工与物流园区岗位都更接近早班长时间块节律。"],
        },
        {
            "id": "warehouse-early-shift",
            "title": "仓储早班工人",
            "segment": "超早峰劳动节律",
            "mask_key": "warehouse-early-shift",
            "fallback_share": 1.6,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "25-54岁", "job": "仓储、分拣、物流支撑岗位", "income": "6K-10K", "household": "生活围绕超早班次", "mobilityMode": "班车、骑行、公交"},
            "rhythmSummary": "凌晨后段起床，上午工作峰最强，下午提前回落",
            "sharedValues": ["准时交接", "低拥挤通达", "恢复性休息"],
            "schedule": schedule_warehouse_early(),
            "metric_bias": {"regularity_bias": 8, "commute_bias": 8, "community_bias": 6, "convergence_bias": 5},
            "evidence": ["仓储岗位能体现早于一般工厂工人的劳动峰。"],
        },
        {
            "id": "industrial-park-commuter",
            "title": "园区通勤蓝领",
            "segment": "园区长链路通勤",
            "mask_key": "industrial-park-commuter",
            "fallback_share": 1.5,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "25-54岁", "job": "园区制造或物流岗位", "income": "8K-12K", "household": "居住与园区工作地相距更远", "mobilityMode": "私家车、班车"},
            "rhythmSummary": "通勤链路更长，工作块依旧稳定，晚间快速回归居家",
            "sharedValues": ["长链路效率", "停车与换乘便利", "稳定工序"],
            "schedule": schedule_industrial_park(),
            "metric_bias": {"commute_bias": 14, "community_bias": 4, "convergence_bias": 3},
            "evidence": ["have_car 与园区岗位组合可提示更长的通勤链路。"],
        },
        {
            "id": "delivery-rider",
            "title": "即时配送骑手",
            "segment": "餐峰高机动劳动",
            "mask_key": "delivery-rider",
            "fallback_share": 0.9,
            "income_tier": "mid",
            "demographics": {"gender": "男性偏多，也包含女性骑手", "age": "20-49岁", "job": "外卖、同城配送", "income": "8K-15K", "household": "工作围绕订单密度快速游走", "mobilityMode": "电动车"},
            "rhythmSummary": "午晚餐高峰极强，全天多个中心短停留，间歇回家恢复",
            "sharedValues": ["平台规则透明", "道路通行效率", "劳动尊严"],
            "schedule": schedule_delivery_rider(),
            "metric_bias": {"regularity_bias": -18, "commute_bias": 18, "community_bias": -6, "convergence_bias": -4},
            "evidence": ["is_deliveryman 字段可以直接支撑即时配送画像。"],
        },
        {
            "id": "ridehailing-driver",
            "title": "网约车司机",
            "segment": "全天拉动型移动工作",
            "mask_key": "ridehailing-driver",
            "fallback_share": 0.8,
            "income_tier": "mid",
            "demographics": {"gender": "男性偏多", "age": "25-54岁", "job": "网约车、出租、司机岗位", "income": "8K-15K", "household": "日内多时段上路接单", "mobilityMode": "机动车"},
            "rhythmSummary": "早晚高峰强，午后短暂休整，晚间再次进入移动工作",
            "sharedValues": ["道路效率", "接单公平", "运营稳定"],
            "schedule": schedule_ridehailing_driver(),
            "metric_bias": {"regularity_bias": -14, "commute_bias": 16, "community_bias": -8, "convergence_bias": -5},
            "evidence": ["is_driver 字段可以帮助识别以机动车为主的移动工作者。"],
        },
        {
            "id": "student-youth",
            "title": "学生与青年学习者",
            "segment": "校园学习节律",
            "mask_key": "student-youth",
            "fallback_share": 4.8,
            "income_tier": "low",
            "demographics": {"gender": "男女均衡", "age": "15-22岁", "job": "学生、青年学习者", "income": "无固定收入或较低", "household": "宿舍、家庭同住或近校租住", "mobilityMode": "步行、骑行、地铁"},
            "rhythmSummary": "白天学习，傍晚社交/运动，周末更弹性",
            "sharedValues": ["同伴归属", "学习机会", "低成本可达"],
            "schedule": schedule_student_standard(),
            "metric_bias": {"community_bias": 8, "convergence_bias": 6},
            "evidence": ["教育类 POI 与学生身份可支撑校园节律画像。"],
        },
        {
            "id": "graduate-intern-youth",
            "title": "研究生/实习青年",
            "segment": "学习与职场过渡",
            "mask_key": "graduate-intern-youth",
            "fallback_share": 2.4,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "22-29岁", "job": "研究生、实习生、初入职场青年", "income": "2K-8K", "household": "学业与工作双重约束", "mobilityMode": "地铁、步行"},
            "rhythmSummary": "白天在学习和实习之间切换，晚间继续补足学业任务",
            "sharedValues": ["机会积累", "低成本通勤", "学习资源可达"],
            "schedule": schedule_graduate_intern(),
            "metric_bias": {"regularity_bias": -4, "community_bias": 4, "convergence_bias": 2},
            "evidence": ["低收入白领与学生身份叠加可形成过渡型青年画像。"],
        },
        {
            "id": "social-exploring-youth",
            "title": "周末社交青年",
            "segment": "晚启动高社交节律",
            "mask_key": "social-exploring-youth",
            "fallback_share": 1.7,
            "income_tier": "mid",
            "demographics": {"gender": "男女均可", "age": "20-29岁", "job": "青年白领、创意或服务岗位", "income": "6K-12K", "household": "第三空间停留较多", "mobilityMode": "地铁、步行、骑行"},
            "rhythmSummary": "起床较晚，下午和夜间外出活跃，周末尤其明显",
            "sharedValues": ["社交活力", "第三空间供给", "夜间安全"],
            "schedule": schedule_social_youth(),
            "metric_bias": {"regularity_bias": -14, "consumption_bias": 6, "community_bias": -4, "convergence_bias": -3},
            "evidence": ["年轻高地铁人群可细分出更偏晚启动与高社交的节律。"],
        },
        {
            "id": "retired-local",
            "title": "退休社区生活者",
            "segment": "低速社区半径",
            "mask_key": "retired-local",
            "fallback_share": 5.2,
            "income_tier": "low",
            "demographics": {"gender": "男女均衡", "age": "60-69岁", "job": "退休、半退休或家庭照护", "income": "养老金/家庭支持", "household": "围绕本地社区生活圈", "mobilityMode": "步行、公交、短距离地铁"},
            "rhythmSummary": "晨间外出、午后居家、傍晚社区活动，避开强高峰",
            "sharedValues": ["邻里互助", "步行安全", "公共服务可及"],
            "schedule": schedule_retired_local(),
            "metric_bias": {"commute_bias": -8, "community_bias": 18, "convergence_bias": 10},
            "evidence": ["退休人群的节律更围绕社区休闲、办事和就近活动展开。"],
        },
        {
            "id": "low-speed-senior",
            "title": "高龄慢行长者",
            "segment": "低频低速外出",
            "mask_key": "low-speed-senior",
            "fallback_share": 2.6,
            "income_tier": "low",
            "demographics": {"gender": "男女均衡", "age": "70岁以上", "job": "高龄退休人群", "income": "养老金为主", "household": "偏向家庭和近邻生活圈", "mobilityMode": "步行、公交短链路"},
            "rhythmSummary": "外出更少、更近、更早，午后和傍晚以居家恢复为主",
            "sharedValues": ["近距离可达", "医疗便利", "慢行安全"],
            "schedule": schedule_low_speed_senior(),
            "metric_bias": {"commute_bias": -18, "community_bias": 20, "convergence_bias": 12},
            "evidence": ["70岁以上长者更适合低频低速、午后恢复的节律。"],
        },
        {
            "id": "active-senior-caregiver",
            "title": "活跃照护型长者",
            "segment": "照护与社区活动双重节律",
            "mask_key": "active-senior-caregiver",
            "fallback_share": 2.1,
            "income_tier": "low",
            "demographics": {"gender": "男女均可", "age": "60-74岁", "job": "退休后仍承担照护与家庭支持", "income": "养老金/家庭支持", "household": "常承担接送或照护事务", "mobilityMode": "步行、公交、地铁短程"},
            "rhythmSummary": "晨间和下午承担照护任务，中间夹杂社区办事和休闲",
            "sharedValues": ["代际支持", "社区互助", "近邻可达"],
            "schedule": schedule_active_senior(),
            "metric_bias": {"commute_bias": -6, "community_bias": 18, "convergence_bias": 11},
            "evidence": ["年轻退休人群中存在更活跃的照护与社区支持角色。"],
        },
    ]


def assemble_personas(population: pd.DataFrame, stay_summary: dict[str, Any]) -> list[dict[str, Any]]:
    masks = persona_population_masks(population)

    observed_peaks = ", ".join(f"{hour:02d}:00" for hour in stay_summary.get("peakStartHours", [])) or "08:00, 17:00"
    common_evidence = [
        f"7天停留抽样的出发/停留开始峰值集中在 {observed_peaks}，与通勤双峰一致。",
        "POI场景中办公、美食、购物等类别占比较高，适合把节律拆成工作、餐饮、生活办事与休闲。",
    ]

    personas = []
    for spec in persona_specifications():
        definition = {
            "id": spec["id"],
            "title": spec["title"],
            "segment": spec["segment"],
            "share": estimate_share(population, masks[spec["mask_key"]], spec["fallback_share"]),
            "demographics": spec["demographics"],
            "rhythmSummary": spec["rhythmSummary"],
            "sharedValues": spec["sharedValues"],
            "schedule": spec["schedule"],
            "evidence": common_evidence + spec.get("evidence", []),
        }
        definition["metrics"] = metrics_from_schedule(definition["schedule"], spec["income_tier"], **spec.get("metric_bias", {}))
        definition["activityTotals"] = activity_totals(definition["schedule"])
        definition["rhythmCalibration"] = rhythm_calibration_for(definition, stay_summary)
        definition["modelNotes"] = {
            "共同价值倾向": "不是由LBS直接观测价值观得出，而是把职业/收入/家庭约束、24小时活动结构、通勤压力、社区黏性和消费弹性转成可解释代理指标；它表达的是同类人在相似时空约束下可能收敛的决策偏好。",
            "主要出行方式": "当前不是用点位速度反推方式。LBS停留表含停留点、开始时间和停留时长，但没有稳定的逐点轨迹速度与方式标签；这里主要用人口表的subway_times、have_car、is_deliveryman、is_driver、airport_times、railway_times及职业年龄规则推断。",
            "节律曲线": definition["rhythmCalibration"]["sourceLabel"],
        }
        definition["llmPrompt"] = prompt_for(definition)
        personas.append(definition)
    return personas


def assemble_occupation_atlas(occupation_catalog: dict[str, Any], stay_summary: dict[str, Any]) -> dict[str, Any]:
    cells = []
    sample_lookup = stay_summary.get("occupationCellSamples", {})
    for cell in occupation_catalog.get("cells", []):
        sample = sample_lookup.get(cell["id"], {})
        top_activities = top_activity_labels(sample.get("activityStarts", {}), top=3)
        evidence = [
            f"LBS人口表抽样中，该职业/性别/年龄单元有 {cell['sampleUsers']} 人，占当前人口抽样 {cell['sampleShare'] * 100:.2f}%。",
            (
                "人口字段代理显示："
                f"工作日地铁次数中位数 {cell['populationIndicators']['subwayWorkdayMedian']}，"
                f"有车标记率 {cell['populationIndicators']['carRate'] * 100:.1f}%，"
                f"配送标记率 {cell['populationIndicators']['deliveryRate'] * 100:.1f}%，"
                f"司机标记率 {cell['populationIndicators']['driverRate'] * 100:.1f}%。"
            ),
            (
                f"收入最常见区间为 {cell['topIncomeBand']['label']}，"
                f"教育水平最常见为 {cell['topEducationLevel']['label']}，"
                f"子女阶段最常见为 {cell['topKidsStage']['label']}。"
            ),
        ]
        if int(sample.get("matchedRows", 0) or 0) >= 100:
            evidence.append(
                f"7天停留抽样匹配 {int(sample.get('matchedRows', 0)):,} 条记录，峰值开始时段 {format_peak_hours(sample.get('peakStartHours', []))}，主要活动起点偏向 {'、'.join(top_activities) or '工作/生活办事'}。"
            )
        else:
            evidence.append("7天停留抽样匹配不足 100 条，节律证据较弱，建议更多依赖人口字段和职业规则。")

        enriched = dict(cell)
        enriched["staySample"] = {
            "matchedRows": int(sample.get("matchedRows", 0) or 0),
            "peakStartHours": sample.get("peakStartHours", []),
            "topActivityStarts": top_activities,
            "hourlyStarts": sample.get("hourlyStarts", {}),
        }
        enriched["rhythmSummary"] = summarize_cell_rhythm(sample)
        enriched["evidence"] = evidence
        cells.append(enriched)

    return {
        "summary": occupation_catalog.get("summary", {}),
        "modelNotes": [
            "这一层是直接由LBS人口表构造的职业画像底表，粒度是 job x gender x age_group。",
            "当前LBS的 job 只有观测到的粗职业类别，因此它不是七普79个职业中类的直接观测值。",
            "如果要对齐上海七普职业中类，应该在这一层之上叠加外部普查职业分类映射或分布权重，而不是直接把LBS job 当作79类职业。",
            "节律证据来自7天停留表抽样中的 start_time 高峰与活动类型起点，不是原始逐点GPS采样频率。",
        ],
        "cells": cells,
    }


def prompt_for(persona: dict[str, Any]) -> str:
    demographics = persona["demographics"]
    values = "、".join(persona["sharedValues"])
    return (
        f"你是上海出行模拟中的一名{persona['title']}。"
        f"年龄与家庭阶段：{demographics['age']}；性别设定：{demographics['gender']}；"
        f"职业与收入：{demographics['job']}，{demographics['income']}。"
        f"你的一天要遵循画像中的24小时节律，优先保持{persona['rhythmSummary']}。"
        f"在做出出行决策时，请显式权衡时间成本、拥挤程度、可达性、家庭/工作约束与共同价值倾向：{values}。"
        "如果地图模块暂未给出具体地点，请先输出活动类型、出行时段、可接受的空间半径和选择理由。"
    )


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    lbs_root = Path(args.lbs_root)
    population, population_summary = read_population(lbs_root, args.population_rows)
    masks = persona_population_masks(population)
    persona_uuids = persona_uuid_sets(population, masks)
    occupation_catalog = build_occupation_cell_catalog(population, args.occupation_min_sample_users)
    census_occupation = read_census_occupation_table(Path(args.census_occupation_xls))
    census_industry_age = read_census_industry_age_tables([Path(path) for path in args.census_industry_age_xls])
    poi_categories, poi_summary = read_poi_categories(lbs_root)
    stay_summary = read_stay_samples(
        lbs_root,
        poi_categories,
        args.max_row_groups_per_day,
        persona_uuids,
        occupation_catalog.get("uuidToCell"),
    )
    personas = assemble_personas(population, stay_summary)
    occupation_atlas = assemble_occupation_atlas(occupation_catalog, stay_summary)
    census_occupation_atlas = assemble_census_occupation_atlas(census_occupation, census_industry_age, population)
    return {
        "generatedAt": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "project": "Shanghai mobility persona platform",
        "activityLabels": ACTIVITY_LABELS,
        "dataSummary": {
            "lbsRoot": str(lbs_root),
            "population": population_summary,
            "poi": poi_summary,
            "staySample": stay_summary,
            "method": [
                "Population attributes are sampled from LBS_pop/上海市.csv.",
                "Stay rhythms are calibrated by reading a small number of parquet row groups per day.",
                "Each persona has its own rhythmCalibration curve. It is built from the persona schedule and blended with matched LBS uuid samples when enough matches are available.",
                "Mobility mode is inferred from population mobility fields and persona rules, not from point-to-point speed.",
                "Occupation atlas cells are grouped directly from observed LBS job x gender x age labels, then enriched with sampled stay rhythms.",
                "Census occupation atlas uses the Shanghai 7th-census 4-6a occupation-middle-category table as an official distribution layer.",
                "Census occupation age cells are estimated from LBS coarse job age distributions because 4-6a has sex and district but no age dimension.",
            ],
            "valueMetricModel": {
                "type": "可解释代理指标，不是价值观问卷或LBS直接观测值",
                "dimensions": {
                    "规律性": "由睡眠/工作/学习/照护等时间块的稳定程度估计。",
                    "通勤压力": "由通勤和移动工作时长、早晚峰暴露程度估计。",
                    "消费弹性": "由收入、消费等级、职业类型和晚间休闲/餐饮节律估计。",
                    "社区黏性": "由居家、照护、生活办事、社区休闲等本地生活圈时长估计。",
                    "共同价值收敛": "由同类人在相似时空约束下的规律性、共享空间/时间重叠和约束清晰度综合估计。",
                },
            },
        },
        "occupationAtlas": occupation_atlas,
        "censusOccupationAtlas": census_occupation_atlas,
        "personas": personas,
    }


def write_outputs(payload: dict[str, Any], out_json: Path, out_js: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_js.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    out_json.write_text(json_text + "\n", encoding="utf-8")
    out_js.write_text("window.SHANGHAI_MOBILITY_PERSONAS = " + json_text + ";\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    write_outputs(payload, Path(args.out_json), Path(args.out_js))
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_js}")
    print(f"Personas: {len(payload['personas'])}")
    print(f"Stay sample rows: {payload['dataSummary']['staySample']['sampledRows']:,}")
    census_summary = payload.get("censusOccupationAtlas", {}).get("summary", {})
    if census_summary.get("available"):
        print(f"Census occupation categories: {census_summary.get('occupationMiddleCategoryCount', 0)}")
        print(f"Estimated census occupation-sex-age cells: {census_summary.get('estimatedOccupationSexAgeCellCount', 0)}")


if __name__ == "__main__":
    main()