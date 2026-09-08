from pathlib import Path
import base64
import json
import os
import gradio as gr
import requests


BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "styles.css"
THEME_CONFIG_PATH = BASE_DIR / "theme_config.json"
LOGO_PATH = BASE_DIR / "logo.png"

# Load API base URL from environment (defaults to localhost for local development)
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8081")
PROCESS_URL = f"{API_BASE_URL}/process"
LANGUAGES_URL = f"{API_BASE_URL}/languages"


def load_theme_config():
    """Load theme configuration from JSON file."""
    try:
        with open(THEME_CONFIG_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Could not load theme config: {e}")
        return {
            "background": {
                "primary": "#0b1120",
                "secondary": "#111827",
                "input": "#020617"
            },
            "text": {
                "primary": "#e5e7eb",
                "secondary": "#94a3b8",
                "placeholder": "#64748b",
                "header": "#f8fafc"
            },
            "borders": {
                "default": "#1e3a5f",
                "input_default": "#334155",
                "input_focus": "#38bdf8"
            },
            "confidence": {
                "green": {"threshold_min": 95, "hex": "#22c55e"},
                "yellow": {"threshold_min": 80, "hex": "#eab308"},
                "orange": {"threshold_min": 60, "hex": "#f97316"},
                "red": {"threshold_min": 0, "hex": "#ef4444"}
            },
            "accent": {
                "primary": "#2563eb",
                "hover": "#1d4ed8",
                "glow": "#38bdf8"
            }
        }


def get_css_with_theme():
    """Load styles.css and inject CSS variables from theme config."""
    theme = load_theme_config()
    
    bg = theme.get("background", {})
    txt = theme.get("text", {})
    brd = theme.get("borders", {})
    acc = theme.get("accent", {})
    
    css_vars = f""":root {{
    --bg-primary: {bg.get("primary", "#0b1120")};
    --bg-secondary: {bg.get("secondary", "#111827")};
    --bg-input: {bg.get("input", "#020617")};
    --text-primary: {txt.get("primary", "#e5e7eb")};
    --text-secondary: {txt.get("secondary", "#94a3b8")};
    --text-placeholder: {txt.get("placeholder", "#64748b")};
    --text-header: {txt.get("header", "#f8fafc")};
    --border-default: {brd.get("default", "#1e3a5f")};
    --border-input: {brd.get("input_default", "#334155")};
    --border-focus: {brd.get("input_focus", "#38bdf8")};
    --accent-primary: {acc.get("primary", "#2563eb")};
    --accent-hover: {acc.get("hover", "#1d4ed8")};
    --accent-glow: {acc.get("glow", "#38bdf8")};
}}

"""

    try:
        with open(CSS_PATH, "r") as f:
            base_css = f.read()
    except Exception as e:
        print(f"Could not load styles.css: {e}")
        base_css = ""

    # Remove the :root block from styles.css since we're injecting it
    base_css = base_css.replace(base_css[:base_css.find("/* Whole page")], "")

    return css_vars + base_css


def image_to_base64(path):
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    return encoded


def get_languages():
    try:
        response = requests.get(LANGUAGES_URL, timeout=10)
        response.raise_for_status()

        data = response.json()
        
        if isinstance(data, dict) and "available_languages" in data:
            languages = data.get("available_languages", [])
        elif isinstance(data, list):
            languages = data
        else:
            languages = []

        if not languages:
            return ["estonian", "finnish", "latvian", "swedish"]

        return languages

    except requests.exceptions.RequestException as error:
        print(f"Could not fetch languages from API: {error}")
        return ["estonian", "finnish", "latvian", "swedish"]


def get_confidence_color(value):
    """Returns HTML span with appropriate color based on confidence percentage."""
    if not isinstance(value, (int, float)):
        return f'<span style="color: #94a3b8;">Not available</span>'
    
    percentage = value * 100
    colors = load_theme_config().get("confidence", {})
    
    if percentage >= colors.get("green", {}).get("threshold_min", 95):
        color = colors.get("green", {}).get("hex", "#22c55e")
    elif percentage >= colors.get("yellow", {}).get("threshold_min", 80):
        color = colors.get("yellow", {}).get("hex", "#eab308")
    elif percentage >= colors.get("orange", {}).get("threshold_min", 60):
        color = colors.get("orange", {}).get("hex", "#f97316")
    else:
        color = colors.get("red", {}).get("hex", "#ef4444")
    
    return f'<span style="color: {color}; font-weight: bold;">{percentage:.2f}%</span>'


def format_seconds(value):
    if isinstance(value, (int, float)):
        return f"{value:.2f} seconds"
    return "Not available"


def process_image(image_path, language, doc_type, rerun, alternative):
    if image_path is None:
        return (
            "Please upload an image first.",
            "",
            "",
            "",
            {},
        )

    try:
        with open(image_path, "rb") as image_file:
            response = requests.post(
                PROCESS_URL,
                params={
                    "lang": language,
                    "doc_type": doc_type,
                    "rerun": rerun,
                    "alternative": alternative,
                },
                files={
                    "file": image_file,
                },
                timeout=180,
            )

        response.raise_for_status()
        data = response.json()

        text = data.get("text", "")

        confidence = data.get("confidence")
        metrics = data.get("metrics", {})
        model_version = data.get("model_version", "Not available")

        summary = (
            f"**Status:** {data.get('status', 'unknown')}\n\n"
            f"**Confidence:** {get_confidence_color(confidence)}\n\n"
            f"**Processing time:** {format_seconds(metrics.get('total_time_sec'))}\n\n"
            f"**Model version:** {model_version}"
        )

        return (
            text,
            summary,
            format_lines(data),
            format_metrics(data),
            data,
        )

    except requests.exceptions.RequestException as error:
        return (
            "",
            f"**Error:** API request failed\n{error}",
            "",
            "",
            {},
        )

    except Exception as error:
        return (
            "",
            f"**Error:** Something went wrong\n{error}",
            "",
            "",
            {},
        )


def format_lines(data):
    lines = data.get("lines", [])

    if not lines:
        return "No line-level results found."

    formatted_lines = []

    for index, line in enumerate(lines, start=1):
        line_number = line.get("line_number", index)
        text = line.get("text", "")
        detection_confidence = line.get("detection_confidence", 1.0)
        recognition_confidence = line.get("recognition_confidence", 0.0)

        formatted_lines.append(
            f"**Line {line_number}:** {text}\n"
            f"&nbsp;&nbsp;&nbsp;&nbsp;Detection: {get_confidence_color(detection_confidence)} | "
            f"Recognition: {get_confidence_color(recognition_confidence)}"
        )

    return "\n\n".join(formatted_lines)


def format_metrics(data):
    metrics = data.get("metrics", {})

    if not metrics:
        return "No metrics found."

    total_time = metrics.get("total_time_sec")
    det_time = metrics.get("detection_time_sec")
    rec_time = metrics.get("recognition_time_sec")
    regions_detected = metrics.get("regions_detected", 0)
    lines_detected = metrics.get("lines_detected", 0)
    lines_with_text = metrics.get("lines_with_text", 0)

    return (
        f"**Total time:** {format_seconds(total_time)}\n\n"
        f"**Detection time:** {format_seconds(det_time)}\n\n"
        f"**Recognition time:** {format_seconds(rec_time)}\n\n"
        f"**Regions detected:** {regions_detected}\n\n"
        f"**Lines detected:** {lines_detected}\n\n"
        f"**Lines with text:** {lines_with_text}"
    )


available_languages = get_languages()
default_language = "finnish" if "finnish" in available_languages else available_languages[0]


with gr.Blocks(title="Handwritten Text Recognition") as demo:
    logo_base64 = image_to_base64(LOGO_PATH)

    gr.HTML(
        f"""
        <div id="app-header">
            <img
                id="app-logo"
                src="data:image/png;base64,{logo_base64}"
                alt="Application logo"
            />
            <div id="app-header-text">
                <h1>Handwritten Text Recognition</h1>
                <p>
                    Transform handwritten manuscript pages (one page at a time) into digital text using advanced AI HTR. ArchXAI system automatically detects text lines
                    and transcribes them in real-time, preserving the natural reading order of your documents. 
                    Note! currently only supports image files of manuscript pages, not PDFs or multi-page documents.
                </p>
            </div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1, elem_classes=["htr-panel"]):
            image_input = gr.Image(
                type="filepath",
                label="Upload image",
            )

            language_input = gr.Radio(
                choices=available_languages,
                value=default_language,
                label="Language of the text",
            )

            doc_type_input = gr.Textbox(
                value="Historical_Manuscript",
                label="Document type",
            )

            rerun_input = gr.Checkbox(
                value=False,
                label="Force re-process",
                info="Run processing again even if a result already exists."
            )

            alternative_input = gr.Checkbox(
                value=False,
                label="Store as alternative result",
                info="Save the result as an alternative version instead of replacing the current one."
            )

            submit_button = gr.Button(
                "Recognize text",
                variant="primary",
            )

        with gr.Column(scale=2, elem_classes=["result-panel"]):
            text_output = gr.Textbox(
                label="Recognized text",
                lines=18,
                elem_classes=["primary-output"],
            )

            summary_output = gr.Markdown(
                label="Summary",
            )

    with gr.Accordion("Line-level results", open=False):
        lines_output = gr.Markdown(
            label="Lines",
        )

    with gr.Accordion("Metrics", open=False):
        metrics_output = gr.Markdown(
            label="Processing metrics",
        )

    with gr.Accordion("Raw API response", open=False):
        raw_output = gr.JSON(
            label="Raw JSON",
        )

    submit_button.click(
        fn=process_image,
        inputs=[
            image_input,
            language_input,
            doc_type_input,
            rerun_input,
            alternative_input,
        ],
        outputs=[
            text_output,
            summary_output,
            lines_output,
            metrics_output,
            raw_output,
        ],
    )


demo.launch(
    theme=gr.themes.Ocean(),
    css=get_css_with_theme(),
    server_name="0.0.0.0",
)
