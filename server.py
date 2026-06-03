#!/usr/bin/env python3
"""
Loss Analysis Tool — On-Prem Spreadsheet Intelligence
======================================================
Upload CSV/XLSX files → pandas profiles the data → LLM identifies loss drivers →
interactive dashboard visualizes findings.

Runs 100% on-prem on the HP ZGX Nano via vLLM.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from datetime import datetime
from typing import Any

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8081")
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen3.6-35B-A3B")
MAX_FILE_SIZE_MB = 50

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("LossAnalysis")

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="Loss Analysis Tool", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory session store
sessions: dict[str, dict] = {}

# ── Pydantic Models ───────────────────────────────────────────────────────────

class FileProfile(BaseModel):
    filename: str
    rows: int
    columns: int
    column_names: list[str]
    dtypes: dict[str, str]
    null_counts: dict[str, int]
    null_percentages: dict[str, float]
    numeric_summary: dict[str, dict[str, float]]
    negative_value_columns: list[str]
    potential_loss_columns: list[str]
    sample_values: dict[str, list]
    date_columns: list[str]
    categorical_columns: list[str]
    categorical_distributions: dict[str, dict[str, int]]

class AnalysisResult(BaseModel):
    session_id: str
    file_count: int
    total_rows: int
    file_profiles: list[FileProfile]
    cross_file_summary: dict[str, Any]
    llm_analysis: dict[str, Any]
    timestamp: str

# ── Sales-loss-related keyword detection ──────────────────────────────────────

LOSS_KEYWORDS = [
    # Deal outcome
    "loss", "lost", "closed_lost", "closed-lost", "reason", "loss_reason",
    "outcome", "result", "disposition", "status", "won", "win",
    # Competition
    "competitor", "competitive", "alternative", "vendor", "incumbent",
    # Pipeline / stage
    "stage", "pipeline", "funnel", "opportunity", "deal", "forecast",
    "probability", "confidence", "commit", "qualified",
    # Financials
    "amount", "revenue", "value", "arr", "acv", "tcv", "mrr",
    "discount", "margin", "price", "pricing", "cost", "budget",
    # Timing / velocity
    "days", "duration", "cycle", "velocity", "aging", "close_date",
    "created", "expected", "forecast_date", "next_step",
    # Engagement
    "champion", "sponsor", "stakeholder", "decision_maker", "authority",
    "contact", "activity", "meeting", "demo", "proposal", "quote",
    # Classification
    "segment", "industry", "vertical", "territory", "region", "source",
    "lead_source", "channel", "product", "product_line", "sku",
    "rep", "owner", "team", "manager",
]


def _is_loss_column(col_name: str) -> bool:
    """Check if a column name suggests loss-related data."""
    normalized = col_name.lower().replace(" ", "_").replace("-", "_")
    return any(kw in normalized for kw in LOSS_KEYWORDS)


# ── Data Profiling ────────────────────────────────────────────────────────────

def profile_dataframe(df: pd.DataFrame, filename: str) -> FileProfile:
    """Generate a comprehensive profile of a DataFrame without sending raw data."""

    # Detect date columns
    date_cols = []
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().head(50)
            if len(sample) > 0:
                try:
                    pd.to_datetime(sample, infer_datetime_format=True)
                    date_cols.append(col)
                except (ValueError, TypeError):
                    pass
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)

    # Numeric columns summary
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    numeric_summary = {}
    for col in numeric_cols:
        desc = df[col].describe()
        numeric_summary[col] = {
            k: round(float(v), 4) for k, v in desc.items()
        }

    # Detect negative value columns
    neg_cols = [
        col for col in numeric_cols
        if (df[col].dropna() < 0).any()
    ]

    # Detect loss-related columns by name
    loss_cols = list(set(
        [col for col in df.columns if _is_loss_column(col)] + neg_cols
    ))

    # Categorical columns (object dtype, <50 unique values)
    cat_cols = [
        col for col in df.select_dtypes(include=["object", "category"]).columns
        if df[col].nunique() < 50 and col not in date_cols
    ]

    # Top-10 value distributions for categoricals
    cat_distributions = {}
    for col in cat_cols[:10]:
        counts = df[col].value_counts().head(10)
        cat_distributions[col] = {str(k): int(v) for k, v in counts.items()}

    # Sample values (first 3 non-null per column, stringified)
    sample_values = {}
    for col in df.columns[:30]:
        vals = df[col].dropna().head(3).tolist()
        sample_values[col] = [str(v) for v in vals]

    return FileProfile(
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        column_names=df.columns.tolist(),
        dtypes={col: str(df[col].dtype) for col in df.columns},
        null_counts={col: int(df[col].isnull().sum()) for col in df.columns},
        null_percentages={
            col: round(df[col].isnull().mean() * 100, 2)
            for col in df.columns
        },
        numeric_summary=numeric_summary,
        negative_value_columns=neg_cols,
        potential_loss_columns=loss_cols,
        sample_values=sample_values,
        date_columns=date_cols,
        categorical_columns=cat_cols,
        categorical_distributions=cat_distributions,
    )


def cross_file_analysis(
    profiles: list[FileProfile], dfs: dict[str, pd.DataFrame]
) -> dict[str, Any]:
    """Generate cross-file summary statistics."""

    # Common columns across files
    all_columns = [set(p.column_names) for p in profiles]
    common_cols = list(set.intersection(*all_columns)) if all_columns else []

    # Aggregate numeric stats across all loss columns
    loss_summary = {}
    for fname, df in dfs.items():
        profile = next(p for p in profiles if p.filename == fname)
        for col in profile.potential_loss_columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                key = f"{fname}::{col}"
                series = df[col].dropna()
                loss_summary[key] = {
                    "file": fname,
                    "column": col,
                    "sum": round(float(series.sum()), 2),
                    "mean": round(float(series.mean()), 4),
                    "min": round(float(series.min()), 4),
                    "max": round(float(series.max()), 4),
                    "count": int(len(series)),
                    "negative_count": int((series < 0).sum()),
                    "negative_sum": round(float(series[series < 0].sum()), 2),
                }

    # Top correlations within each file (numeric cols only)
    correlations = {}
    for fname, df in dfs.items():
        num_df = df.select_dtypes(include="number")
        if len(num_df.columns) >= 2:
            corr_matrix = num_df.corr()
            pairs = []
            for i, c1 in enumerate(corr_matrix.columns):
                for c2 in corr_matrix.columns[i + 1:]:
                    val = corr_matrix.loc[c1, c2]
                    if abs(val) > 0.5 and not pd.isna(val):
                        pairs.append({
                            "col_a": c1,
                            "col_b": c2,
                            "correlation": round(float(val), 4),
                        })
            pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
            if pairs:
                correlations[fname] = pairs[:15]

    # Total pipeline value: sum monetary columns (amount, value, revenue, arr, acv, tcv, mrr)
    monetary_keywords = {"amount", "value", "revenue", "arr", "acv", "tcv", "mrr", "deal_size", "price"}
    total_pipeline_value = 0.0
    for fname, df in dfs.items():
        for col in df.columns:
            normalized = col.lower().replace(" ", "_").replace("-", "_")
            if normalized in monetary_keywords and pd.api.types.is_numeric_dtype(df[col]):
                total_pipeline_value += float(df[col].dropna().sum())

    return {
        "common_columns": common_cols,
        "loss_summary": loss_summary,
        "correlations": correlations,
        "total_files": len(profiles),
        "total_rows": sum(p.rows for p in profiles),
        "total_pipeline_value": round(total_pipeline_value, 2),
    }


# ── LLM Integration ──────────────────────────────────────────────────────────

ANALYSIS_SYSTEM_PROMPT = """\
You are a sales operations analyst specializing in closed-lost deal analysis and win/loss intelligence.
You are given statistical profiles of sales pipeline spreadsheet data — NOT raw data.
Your job is to identify why deals are being lost, where the pipeline is leaking, and what the sales team can do differently.

Think about:
- Loss reason distribution: which reasons dominate and what they reveal about sales execution vs market conditions
- Competitive displacement: which competitors are winning, in which verticals, and at which deal sizes
- Stage attrition: where in the funnel are deals dying — early (qualification) vs late (negotiation)
- Rep performance variance: are losses concentrated with specific reps, regions, or territories
- Deal velocity: do longer sales cycles correlate with losses; are deals stalling at specific stages
- Pricing/discount patterns: is discounting correlated with wins or are deals being lost on price regardless
- Segment patterns: are certain industries, deal sizes, or product lines disproportionately lost
- Lead source quality: do certain channels produce deals that close vs deals that die
- Champion/engagement gaps: are deals lost due to lack of internal champion or insufficient buyer engagement

Respond ONLY with a valid JSON object (no markdown, no backticks, no preamble). Use this schema:

{
  "executive_summary": "2-3 sentence overview of the win/loss situation and the single biggest takeaway",
  "loss_drivers": [
    {
      "rank": 1,
      "name": "Short descriptive name (e.g. 'Price Losses in Enterprise Segment')",
      "description": "Detailed explanation: what is happening, why it matters, and what it suggests about sales execution or market positioning",
      "estimated_impact": "High/Medium/Low",
      "evidence": "Specific data points from the profiles that support this (column names, distributions, stats)",
      "affected_files": ["filename1.csv"]
    }
  ],
  "anomalies": [
    {
      "description": "What's unusual (e.g. a rep with 0% win rate, a vertical with no wins, an outlier deal size)",
      "severity": "Critical/Warning/Info",
      "location": "Which file and column",
      "recommendation": "What to investigate or act on"
    }
  ],
  "patterns": [
    {
      "description": "Recurring pattern across the data (e.g. 'Deals over $200K lost to competitors take 80+ days')",
      "implications": "What this means for pipeline strategy, forecasting, or coaching"
    }
  ],
  "recommendations": [
    {
      "priority": 1,
      "action": "Specific action for sales leadership (e.g. 'Implement competitive battle cards for Dell in Manufacturing')",
      "rationale": "Why this matters based on the data",
      "expected_impact": "What improvement to expect (e.g. 'Could recover 15% of competitive losses in this segment')"
    }
  ],
  "charts": [
    {
      "id": "chart_1",
      "type": "bar|line|pie|doughnut|scatter",
      "title": "Chart title",
      "description": "What this chart reveals about win/loss patterns",
      "data_source": "Which file::column to visualize",
      "group_by": "Optional: which column to group/segment by"
    }
  ]
}

Be specific. Reference actual column names and filenames from the profiles.
Focus on actionable sales intelligence, not generic CRM advice.
Prioritize insights that a VP of Sales could act on in the next quarter.
If data is insufficient to draw a conclusion, say so explicitly.
Do NOT wrap your response in markdown code blocks. Return raw JSON only.\
"""


async def call_llm(prompt: str) -> str:
    """Send a prompt to vLLM and return the response text."""
    payload = {
        "model": VLLM_MODEL,
        "messages": [
            {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 32768,
        "temperature": 0.3,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    async with httpx.AsyncClient(timeout=300.0) as client:
        log.info("Sending analysis request to vLLM...")
        t0 = time.time()
        resp = await client.post(f"{VLLM_URL}/v1/chat/completions", json=payload)
        elapsed = time.time() - t0
        log.info(f"vLLM responded in {elapsed:.1f}s (status {resp.status_code})")

        if resp.status_code != 200:
            log.error(f"vLLM error: {resp.text}")
            raise HTTPException(502, f"LLM service returned {resp.status_code}")

        data = resp.json()
        return data["choices"][0]["message"]["content"]


def parse_llm_json(raw: str) -> dict:
    """Parse LLM output as JSON, handling common formatting issues."""
    text = raw.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    if text.startswith("json"):
        text = text[4:].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        log.warning(f"Failed to parse LLM JSON: {e}")
        return {
            "executive_summary": "Analysis completed but structured output could not be parsed.",
            "raw_response": raw[:3000],
            "loss_drivers": [],
            "anomalies": [],
            "patterns": [],
            "recommendations": [],
            "charts": [],
        }


# ── Chart Data Generation ────────────────────────────────────────────────────

def generate_chart_data(
    chart_configs: list[dict], dfs: dict[str, pd.DataFrame],
    profiles: list[FileProfile],
) -> list[dict]:
    """Generate actual chart data from LLM-suggested chart configs."""
    charts = []

    for cfg in chart_configs[:8]:  # Cap at 8 charts
        chart_id = cfg.get("id", f"chart_{len(charts)}")
        chart_type = cfg.get("type", "bar")
        title = cfg.get("title", "Chart")
        description = cfg.get("description", "")
        data_source = cfg.get("data_source", "")
        group_by = cfg.get("group_by")

        # Parse data_source "filename::column"
        parts = data_source.split("::")
        if len(parts) == 2:
            fname, col = parts[0].strip(), parts[1].strip()
        else:
            # Try to find the column across files
            col = data_source.strip()
            fname = None
            for f, df in dfs.items():
                if col in df.columns:
                    fname = f
                    break

        if not fname or fname not in dfs or col not in dfs[fname].columns:
            # Skip chart if data source can't be resolved
            continue

        df = dfs[fname]
        chart_data = {"id": chart_id, "type": chart_type,
                      "title": title, "description": description}

        try:
            if group_by and group_by in df.columns:
                grouped = df.groupby(group_by)[col].sum().sort_values(ascending=False).head(15)
                chart_data["labels"] = [str(x) for x in grouped.index.tolist()]
                chart_data["values"] = [round(float(v), 2) for v in grouped.values]
            elif chart_type in ("pie", "doughnut") and df[col].dtype == "object":
                counts = df[col].value_counts().head(10)
                chart_data["labels"] = counts.index.tolist()
                chart_data["values"] = counts.values.tolist()
            elif pd.api.types.is_numeric_dtype(df[col]):
                # For numeric, check if there's a date column to use as x-axis
                profile = next((p for p in profiles if p.filename == fname), None)
                if profile and profile.date_columns:
                    date_col = profile.date_columns[0]
                    temp = df[[date_col, col]].dropna()
                    try:
                        temp[date_col] = pd.to_datetime(temp[date_col])
                        temp = temp.sort_values(date_col)
                        # Bin to manageable number of points
                        if len(temp) > 100:
                            temp = temp.set_index(date_col).resample("W").sum().reset_index()
                        chart_data["labels"] = [str(d.date()) if hasattr(d, 'date') else str(d)
                                               for d in temp[date_col]]
                        chart_data["values"] = [round(float(v), 2) for v in temp[col]]
                    except Exception:
                        chart_data["labels"] = list(range(min(len(df), 50)))
                        chart_data["values"] = [round(float(v), 2)
                                               for v in df[col].head(50).tolist()]
                else:
                    chart_data["labels"] = list(range(min(len(df), 50)))
                    chart_data["values"] = [round(float(v), 2)
                                           for v in df[col].head(50).tolist()]
            else:
                continue

            charts.append(chart_data)
        except Exception as e:
            log.warning(f"Chart generation failed for {chart_id}: {e}")
            continue

    return charts


# Also generate some automatic charts from the loss summary
def generate_auto_charts(
    profiles: list[FileProfile], dfs: dict[str, pd.DataFrame],
    cross_summary: dict,
) -> list[dict]:
    """Generate automatic overview charts regardless of LLM suggestions."""
    auto_charts = []

    # Chart: Loss totals by file
    loss_summary = cross_summary.get("loss_summary", {})
    if loss_summary:
        file_losses = {}
        for key, info in loss_summary.items():
            fname = info["file"]
            neg_sum = abs(info.get("negative_sum", 0))
            total = abs(info.get("sum", 0))
            val = neg_sum if neg_sum > 0 else total
            file_losses[fname] = file_losses.get(fname, 0) + val

        if file_losses:
            auto_charts.append({
                "id": "auto_loss_by_file",
                "type": "bar",
                "title": "Total Loss Amount by File",
                "description": "Aggregate loss values across each uploaded file",
                "labels": list(file_losses.keys()),
                "values": [round(v, 2) for v in file_losses.values()],
            })

    # Chart: Row counts by file
    auto_charts.append({
        "id": "auto_rows_by_file",
        "type": "doughnut",
        "title": "Data Volume by File",
        "description": "Number of rows in each uploaded file",
        "labels": [p.filename for p in profiles],
        "values": [p.rows for p in profiles],
    })

    # Chart: Null percentage heatmap data (top 10 worst columns)
    null_data = []
    for p in profiles:
        for col, pct in p.null_percentages.items():
            if pct > 0:
                null_data.append({"file": p.filename, "column": col, "pct": pct})
    null_data.sort(key=lambda x: x["pct"], reverse=True)
    if null_data:
        top_nulls = null_data[:15]
        auto_charts.append({
            "id": "auto_null_rates",
            "type": "bar",
            "title": "Top Data Quality Issues (% Missing)",
            "description": "Columns with highest null rates — potential data quality problems",
            "labels": [f"{d['column']} ({d['file'][:15]})" for d in top_nulls],
            "values": [round(d["pct"], 1) for d in top_nulls],
        })

    # Chart: Top categorical distributions for loss-related categoricals
    for p in profiles:
        for col in p.potential_loss_columns:
            if col in p.categorical_distributions and col not in p.date_columns:
                dist = p.categorical_distributions[col]
                auto_charts.append({
                    "id": f"auto_cat_{p.filename}_{col}".replace(".", "_"),
                    "type": "pie",
                    "title": f"Distribution: {col} ({p.filename})",
                    "description": f"Category breakdown for loss-related column",
                    "labels": list(dist.keys())[:10],
                    "values": list(dist.values())[:10],
                })
                break  # one per file max

    return auto_charts


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(html_path.read_text())


@app.get("/api/health")
async def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    """Upload CSV/XLSX files and return a session ID."""
    session_id = str(uuid.uuid4())[:8]
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    uploaded = []
    for f in files:
        if not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in (".csv", ".xlsx", ".xls", ".tsv"):
            continue

        content = await f.read()
        if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
            continue

        dest = session_dir / f.filename
        dest.write_bytes(content)
        uploaded.append(f.filename)

    if not uploaded:
        raise HTTPException(400, "No valid CSV/XLSX files uploaded.")

    sessions[session_id] = {
        "files": uploaded,
        "dir": str(session_dir),
        "status": "uploaded",
        "created": datetime.now().isoformat(),
    }

    log.info(f"Session {session_id}: uploaded {len(uploaded)} files")
    return {"session_id": session_id, "files": uploaded}


@app.post("/api/analyze/{session_id}")
async def analyze(session_id: str):
    """Run the full analysis pipeline on uploaded files."""
    if session_id not in sessions:
        raise HTTPException(404, "Session not found. Please upload files first.")

    session = sessions[session_id]
    session["status"] = "analyzing"
    session_dir = Path(session["dir"])

    # 1. Load all files into DataFrames
    dfs: dict[str, pd.DataFrame] = {}
    for fname in session["files"]:
        fpath = session_dir / fname
        ext = Path(fname).suffix.lower()
        try:
            if ext == ".csv":
                dfs[fname] = pd.read_csv(fpath, low_memory=False)
            elif ext == ".tsv":
                dfs[fname] = pd.read_csv(fpath, sep="\t", low_memory=False)
            elif ext in (".xlsx", ".xls"):
                dfs[fname] = pd.read_excel(fpath)
            log.info(f"  Loaded {fname}: {dfs[fname].shape}")
        except Exception as e:
            log.error(f"  Failed to load {fname}: {e}")

    if not dfs:
        raise HTTPException(400, "Could not parse any of the uploaded files.")

    # 2. Profile each file
    profiles = [profile_dataframe(df, fname) for fname, df in dfs.items()]

    # 3. Cross-file analysis
    cross_summary = cross_file_analysis(profiles, dfs)

    # 4. Build LLM prompt from profiles
    prompt_parts = [
        f"I have {len(profiles)} spreadsheet files with a total of "
        f"{cross_summary['total_rows']} rows of sales pipeline data (closed-lost deals). "
        f"Analyze the data profiles below to identify why deals are being lost, "
        f"which segments/reps/competitors are most affected, and what the sales "
        f"team should change. Focus on actionable win/loss intelligence.\n",
    ]

    for p in profiles:
        prompt_parts.append(f"\n--- FILE: {p.filename} ({p.rows} rows, {p.columns} columns) ---")
        prompt_parts.append(f"Columns: {', '.join(p.column_names)}")
        prompt_parts.append(f"Data types: {json.dumps(p.dtypes)}")
        prompt_parts.append(f"Potential loss columns: {p.potential_loss_columns}")
        prompt_parts.append(f"Columns with negative values: {p.negative_value_columns}")
        prompt_parts.append(f"Date columns: {p.date_columns}")
        prompt_parts.append(f"Categorical columns: {p.categorical_columns}")

        if p.numeric_summary:
            prompt_parts.append(f"Numeric summary:\n{json.dumps(p.numeric_summary, indent=2)}")
        if p.null_percentages:
            high_nulls = {k: v for k, v in p.null_percentages.items() if v > 5}
            if high_nulls:
                prompt_parts.append(f"High null rates (>5%): {json.dumps(high_nulls)}")
        if p.categorical_distributions:
            prompt_parts.append(
                f"Category distributions:\n{json.dumps(p.categorical_distributions, indent=2)}"
            )
        if p.sample_values:
            prompt_parts.append(f"Sample values: {json.dumps(p.sample_values)}")

    if cross_summary["loss_summary"]:
        prompt_parts.append(f"\n--- LOSS SUMMARY ---")
        prompt_parts.append(json.dumps(cross_summary["loss_summary"], indent=2))

    if cross_summary["correlations"]:
        prompt_parts.append(f"\n--- STRONG CORRELATIONS (|r| > 0.5) ---")
        prompt_parts.append(json.dumps(cross_summary["correlations"], indent=2))

    prompt_parts.append(
        "\nBased on these profiles, identify the top reasons deals are being lost, "
        "flag anomalies in rep performance or pipeline patterns, and suggest "
        "specific charts that would best visualize the win/loss intelligence. "
        "Reference actual file and column names."
    )

    prompt = "\n".join(prompt_parts)
    log.info(f"Analysis prompt: {len(prompt)} chars")

    # 5. Call LLM
    try:
        raw_response = await call_llm(prompt)
        llm_analysis = parse_llm_json(raw_response)
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"LLM call failed: {e}")
        llm_analysis = {
            "executive_summary": f"LLM analysis unavailable: {str(e)}. "
                                 "Statistical profiles are still available below.",
            "loss_drivers": [],
            "anomalies": [],
            "patterns": [],
            "recommendations": [],
            "charts": [],
        }

    # 6. Generate chart data
    llm_charts = generate_chart_data(
        llm_analysis.get("charts", []), dfs, profiles
    )
    auto_charts = generate_auto_charts(profiles, dfs, cross_summary)
    all_charts = auto_charts + llm_charts

    # 7. Build result
    result = AnalysisResult(
        session_id=session_id,
        file_count=len(profiles),
        total_rows=cross_summary["total_rows"],
        file_profiles=profiles,
        cross_file_summary=cross_summary,
        llm_analysis=llm_analysis,
        timestamp=datetime.now().isoformat(),
    )

    # Store result
    session["status"] = "complete"
    session["result"] = result.model_dump()
    session["charts"] = all_charts

    log.info(f"Session {session_id}: analysis complete, {len(all_charts)} charts generated")
    return {
        "status": "complete",
        "result": result.model_dump(),
        "charts": all_charts,
    }


@app.get("/api/result/{session_id}")
async def get_result(session_id: str):
    """Retrieve analysis results for a session."""
    if session_id not in sessions:
        raise HTTPException(404, "Session not found.")
    session = sessions[session_id]
    if session["status"] != "complete":
        return {"status": session["status"]}
    return {
        "status": "complete",
        "result": session["result"],
        "charts": session.get("charts", []),
    }