"""Streamlit demo for single-student and CSV predictions through FastAPI."""

import csv
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Support launching this file directly with `streamlit run` from the repository.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.settings import ROOT, load_config

MAX_FILE_BYTES = 1_048_576
REQUEST_TIMEOUT_SECONDS = 30
MAX_SAFE_INTEGER = 2**53 - 1


def _api_request(url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Send JSON to the configured API without echoing raw input on failure."""
    request = Request(
        url + path,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code in (400, 422):
            try:
                detail = json.loads(error.read(4096)).get("detail")
            except (ValueError, OSError, AttributeError):
                detail = None
            if not isinstance(detail, str) or len(detail) > 500:
                detail = "The API rejected this record. Check the feature values and types."
            raise ValueError(detail) from None
        raise ValueError(f"The API could not complete the request (HTTP {error.code}).") from None
    except (URLError, TimeoutError, OSError) as error:
        raise ValueError("The prediction API is unavailable. Make sure it is running.") from error
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("The prediction API returned an unreadable response.") from error


def parse_batch(
    data: bytes, schema: dict[str, Any], delimiter: str, max_rows: int
) -> tuple[list[dict[str, int | float]], bool]:
    """Decode a bounded, UTF-8 CSV using precisely the training feature names."""
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("Upload a nonempty UTF-8 CSV of at most 1 MiB.")
    features = schema["features"]
    required = set(features)
    integers = set(schema["integer_features"])
    target = schema["target"]
    try:
        reader = csv.reader(
            io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter=delimiter, strict=True
        )
        header = next(reader, [])
        allowed = required | {target}
        if len(header) != len(set(header)) or required - set(header) or set(header) - allowed:
            raise ValueError(
                "The header must include each dataset feature exactly once. "
                "Download the template to compare your column names."
            )
        feature_positions = {name: header.index(name) for name in features}
        rows: list[dict[str, int | float]] = []
        for values in reader:
            if not values:
                continue
            if len(rows) >= max_rows:
                raise ValueError(f"Upload at most {max_rows:,} student records per batch.")
            if len(values) != len(header):
                raise ValueError(f"CSV line {reader.line_num} has the wrong number of values.")
            row: dict[str, int | float] = {}
            for name in features:
                try:
                    raw = values[feature_positions[name]]
                    value = int(raw) if name in integers else float(raw)
                    if isinstance(value, int) and abs(value) > MAX_SAFE_INTEGER:
                        raise ValueError("Integer exceeds the exact supported range")
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError("Non-finite value")
                except ValueError:
                    raise ValueError(
                        f"CSV line {reader.line_num}: enter a valid number for {name.strip()}."
                    ) from None
                row[name] = value
            rows.append(row)
    except (UnicodeError, csv.Error):
        raise ValueError(
            "The file is not a valid UTF-8 CSV. Check its format and separator."
        ) from None
    if not rows:
        raise ValueError("The CSV must have at least one data row.")
    return rows, target in header


def _csv_header(columns: list[str], delimiter: str) -> str:
    """Serialize exact feature names for a downloadable CSV template."""
    output = io.StringIO(newline="")
    csv.writer(output, delimiter=delimiter).writerow(columns)
    return output.getvalue()


def main() -> None:
    """Render the demo, sending data to the API only after user submission."""
    import streamlit as st

    st.set_page_config(page_title="Student outcome classifier", page_icon="🎓", layout="wide")
    st.title("Student outcome classifier")
    st.write(
        "Explore how the model classifies university outcomes from first-year data. "
        "Use synthetic or approved de-identified records only."
    )
    st.caption(
        "Research demo. Class scores are not calibrated risk estimates and should not "
        "be used to automate decisions about students."
    )

    cfg = load_config()
    data = cfg["data"]
    features = data["features"]
    with (ROOT / data["contract_path"]).open(encoding="utf-8") as source:
        contract = json.load(source)["fields"]
    max_rows = cfg.get("serving", {}).get("max_batch_size", 1000)
    default_delimiter = data["delimiter"]
    api_url = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    st.markdown(
        "[Look up feature definitions and category codes](https://doi.org/10.24432/C5MC89) "
        "before entering a record."
    )
    single_tab, batch_tab = st.tabs(["One student", "CSV batch"])

    with single_tab:
        st.caption(
            "Enter all fields, including second-semester results. The initial values are independent dataset defaults, not a real student profile."
        )
        with st.form("single_prediction"):
            record: dict[str, int | float] = {}
            columns = st.columns(3)
            for index, name in enumerate(features):
                field = contract[name]
                column = columns[index % len(columns)]
                if "allowed" in field:
                    options = field["allowed"]
                    record[name] = column.selectbox(
                        name.strip(),
                        options,
                        index=options.index(field["default"]),
                        key=f"feature_{index}",
                    )
                else:
                    cast = int if field["type"] == "integer" else float
                    record[name] = column.number_input(
                        name.strip(),
                        min_value=cast(field["minimum"]),
                        max_value=cast(field["maximum"]),
                        value=cast(field["default"]),
                        step=cast(1) if cast is int else 0.1,
                        key=f"feature_{index}",
                    )
            submitted = st.form_submit_button("Get prediction", type="primary")
        if submitted:
            try:
                with st.spinner("Scoring the record…"):
                    result = _api_request(api_url, "/predict", record)
            except ValueError as error:
                st.error(str(error))
            else:
                outcome, dropout, graduate = st.columns(3)
                outcome.metric("Predicted class", result["prediction"])
                dropout.metric("Dropout score", f"{result['dropout_probability']:.1%}")
                graduate.metric("Graduate score", f"{result['graduate_probability']:.1%}")

                explanation = result.get("explanation")
                if explanation:
                    st.subheader("What moved the model score?")
                    st.caption(
                        "Positive values favor Graduate; negative values favor Dropout. "
                        "These are contributions to the model's log-odds, not probabilities or causal effects."
                    )
                    st.metric(
                        "Graduate log-odds",
                        f"{explanation['graduate_log_odds']:+.3f}",
                        delta=f"{explanation['graduate_log_odds'] - explanation['baseline_log_odds']:+.3f} vs baseline",
                    )
                    contributions = explanation["contributions"]
                    if contributions:
                        st.bar_chart(
                            contributions,
                            x="feature",
                            y="contribution_log_odds",
                            horizontal=True,
                            sort=False,
                        )
                        st.caption(
                            "Only the highest-impact positive and negative contributions are shown."
                        )

    with batch_tab:
        st.caption(f"Upload up to {max_rows:,} rows. Maximum file size: 1 MiB.")
        separators = list(dict.fromkeys((default_delimiter, ";", ",")))
        delimiter = st.selectbox(
            "CSV separator",
            separators,
            format_func=lambda value: {";": "Semicolon (;)", ",": "Comma (,)"}.get(
                value, repr(value)
            ),
        )
        st.download_button(
            "Download CSV header",
            data=_csv_header(features, delimiter),
            file_name="student_features.csv",
            mime="text/csv",
        )
        upload = st.file_uploader("Select a feature CSV", type=["csv"])
        if st.button("Score batch", type="primary", disabled=upload is None) and upload is not None:
            try:
                rows, dropped_target = parse_batch(upload.getvalue(), data, delimiter, max_rows)
                with st.spinner("Scoring the batch…"):
                    result = _api_request(api_url, "/predict-batch", {"students": rows})
            except ValueError as error:
                st.error(str(error))
            else:
                if dropped_target:
                    st.info("The target column was excluded from predictions.")
                predictions = result["predictions"]
                st.success(f"Scored {len(predictions):,} rows in upload order.")
                st.dataframe(
                    predictions,
                    hide_index=True,
                    column_config={
                        "dropout_probability": st.column_config.NumberColumn(
                            "Dropout score", format="percent"
                        ),
                        "graduate_probability": st.column_config.NumberColumn(
                            "Graduate score", format="percent"
                        ),
                    },
                )


if __name__ == "__main__":
    main()
