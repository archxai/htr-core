from pathlib import Path
import base64
import io
import json
import os
import time
import mimetypes
import gradio as gr
import requests
from PIL import Image

# =============================================================================
# TIMEOUT CONFIGURATION
# =============================================================================
# Maximum time to wait for HTR API response (in seconds)
# Large historical documents with many text lines can take 5-10+ minutes
DEFAULT_TIMEOUT = 600  # 10 minutes

# Timeout for fetching boxed images
IMAGE_FETCH_TIMEOUT = 60  # 1 minute

# Timeout for language API calls
LANGUAGE_API_TIMEOUT = 30  # 30 seconds

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "styles.css"
THEME_CONFIG_PATH = BASE_DIR / "theme_config.json"
LOGO_PATH = BASE_DIR / "logo.png"

# Load API base URL from environment
# Defaults are set for Docker networking - use service names, not localhost
API_BASE_URL = os.getenv("API_BASE_URL", "http://htr-api:8081")
IMAGES_API_URL = os.getenv("IMAGES_API_URL", "http://data-retriever:8000")
PROCESS_URL = f"{API_BASE_URL}/process"
LANGUAGES_URL = f"{API_BASE_URL}/languages"

try:
    accessibility_statement = Path(
        BASE_DIR / "content" / "accessibility_statement.md"
    ).read_text(encoding="utf-8")
except FileNotFoundError:
    accessibility_statement = "Accessibility statement not configured. You will need to create and configure an accessibility statement for your deployment of this service."

# Used only if the API's /languages can't be reached
DEFAULT_LANGUAGES = [
    {"code": code, "name": code.capitalize(), "short_description": None, "description": None, "cyrillic": "optional"}
    for code in ("estonian", "finnish", "latvian", "swedish")
]

# Project info
ARCHXAI_WEBSITE = "https://centralbaltic.eu/project/archxai/"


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
    """
    Language profiles from the API's /languages, as a list of dicts with at
    least code, name, description and cyrillic ("none" | "optional" | "always").
    """
    max_retries = 12
    retry_delay = 5

    for attempt in range(max_retries):
        try:
            response = requests.get(LANGUAGES_URL, timeout=LANGUAGE_API_TIMEOUT)
            response.raise_for_status()

            data = response.json()

            if isinstance(data, dict) and "available_languages" in data:
                languages = data.get("available_languages", [])
            elif isinstance(data, list):
                languages = data
            else:
                languages = []

            profiles = []
            for lang in languages:
                if isinstance(lang, str):  # old API: plain codes
                    lang = {"code": lang}
                if isinstance(lang, dict) and lang.get("code"):
                    profiles.append({
                        "code": lang["code"],
                        "name": lang.get("name") or lang["code"].capitalize(),
                        "short_description": lang.get("short_description"),
                        "description": lang.get("description"),
                        "cyrillic": lang.get("cyrillic", "none"),
                        "cyrillic_model": lang.get("cyrillic_model"),
                        "repo_id": lang.get("repo_id"),
                        "detector": lang.get("detector"),
                    })
            return profiles or DEFAULT_LANGUAGES

        except requests.exceptions.RequestException as error:
            if attempt < max_retries - 1:
                print(f"Could not fetch languages (attempt {attempt + 1}/{max_retries}), retrying in {retry_delay}s...")
                time.sleep(retry_delay)
            else:
                print(f"Could not fetch languages from API: {error}")
                return DEFAULT_LANGUAGES

    return DEFAULT_LANGUAGES


def language_choices(profiles):
    """Dropdown choices: (label shown, value sent to the API)."""
    choices = []
    for p in profiles:
        label = p["name"]
        # Use short_description for dropdown if available, otherwise fall back to description
        short_desc = p.get("short_description") or p.get("description")
        if short_desc:
            label = f"{label} — {short_desc}"
        choices.append((label, p["code"]))
    return choices


def language_details(code):
    """Markdown describing the selected profile."""
    profile = PROFILES.get(code)
    if not profile:
        return ""
    parts = [f"**{profile['name']}**"]
    if profile.get("description"):
        parts.append(profile["description"])
    models = []

    if profile.get("repo_id"):
        models.append(
            f"**Recognition model:**  \n`{profile['repo_id']}`"
        )

    if profile.get("detector"):
        detector = "Paddle" if profile["detector"] == "paddle" else "RF-DETR"
        models.append(
            f"**Detection:**  \n{detector}"
        )

    if profile.get("cyrillic") == "always":
        models.append("**Cyrillic:**  \nAll lines are read as Cyrillic")
    elif profile.get("cyrillic") == "optional" and profile.get("cyrillic_model"):
        models.append(
            f"**Optional Cyrillic model:**  \n`{profile['cyrillic_model']}`"
        )

    if models:
        parts.append("\n\n".join(models))
    return "\n\n".join(parts)


def cyrillic_checkbox_state(code):
    """Checkbox update for the selected profile."""
    support = PROFILES.get(code, {}).get("cyrillic", "none")
    if support == "optional":
        return gr.update(value=False, interactive=True,
                         info="Detect the writing system of each line and read Cyrillic lines "
                              "with the Cyrillic model. Slower; use for documents that mix scripts.")
    if support == "always":
        return gr.update(value=True, interactive=False,
                         info="This model reads every line as Cyrillic.")
    return gr.update(value=False, interactive=False,
                     info="Not available for this model.")


def on_language_change(code):
    return language_details(code), cyrillic_checkbox_state(code)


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


def fetch_boxed_image(doc_id: int):
    """Fetch the boxed image from the images API and return as PIL Image."""
    if not doc_id:
        return None
    
    try:
        url = f"{IMAGES_API_URL}/images/document/{doc_id}"
        print(f"[DEBUG] Fetching boxed image from {url}")
        response = requests.get(url, params={"boxed": "true"}, timeout=IMAGE_FETCH_TIMEOUT)
        response.raise_for_status()
        
        data = response.json()
        images = data.get("images", [])
        
        if images:
            # Get the first image from the list
            first_image = images[0]
            hex_data = first_image.get("data")
            if hex_data:
                image_bytes = bytes.fromhex(hex_data)
                return Image.open(io.BytesIO(image_bytes))
        
        return None
    except requests.exceptions.RequestException as e:
        print(f"[DEBUG] Failed to fetch boxed image: {e}")
        return None
    except Exception as e:
        print(f"[DEBUG] Error processing boxed image: {e}")
        return None


def process_image(image_path, language, cyrillic, doc_type, rerun, alternative):
    """
    Process image through HTR pipeline.
    
    All languages (including Russian) go through the main API, which runs
    the nafrec pipeline:
    1. Text region and line detection
    2. Script classification (latin / cyrillic), when the language has both models
    3. Text recognition with the matching model, in reading order
    
    Note: Processing large historical documents with many text lines can take
    several minutes. The timeout is set to 10 minutes to accommodate this.
    """
    print(f"[DEBUG] process_image called with language={language}")

    if image_path is None:
        return (
            "Please upload an image first.",
            "",
            "",
            "",
            {},
            None,
        )

    print(f"[DEBUG] Routing all languages (including {language}) to HTR API")

    try:
        with open(image_path, "rb") as image_file:
            content_type, _ = mimetypes.guess_type(image_path)
            if content_type is None:
                content_type = "image/jpeg"

            params = {
                "lang": language.lower(),
                "doc_type": doc_type,
                "rerun": rerun,
                "alternative": alternative,
                "mode": "Balanced",
            }
            # Only for latin profiles; "always" profiles detect Cyrillic by themselves
            if cyrillic and PROFILES.get(language, {}).get("cyrillic") == "optional":
                params["cyrillic"] = True

            response = requests.post(
                PROCESS_URL,
                params=params,
                files={
                    "file": (os.path.basename(image_path), image_file, content_type),
                },
                timeout=DEFAULT_TIMEOUT,  # Use configured timeout (10 minutes)
            )

        print(f"[DEBUG] HTR API response status: {response.status_code}")

        if response.status_code != 200:
            print(f"[DEBUG] HTR API error response: {response.text}")

        response.raise_for_status()
        data = response.json()

        # Debug: log backend info
        model_meta = data.get("model_version", "unknown")
        print(f"[DEBUG] Recognition model: {model_meta}")

        text = data.get("text", "")
        confidence = data.get("confidence", 0.0)
        model_version = data.get("model_version", "Not available")

        # Calculate average confidence from lines if overall confidence is missing
        if not confidence:
            lines = data.get("lines", [])
            if lines:
                confidences = [line["confidence"] for line in lines if isinstance(line.get("confidence"), (int, float))]
                confidence = sum(confidences) / len(confidences) if confidences else 0.0

        # Get detected language
        detected_lang = data.get("detected_language_code")

        # Build metrics from response
        metrics = {}
        total_time = data.get("processing_time_ms")
        if total_time:
            metrics["total_time_sec"] = total_time / 1000

        summary = (
            f"**Status:** {data.get('status', 'unknown')}\n\n"
            f"**Confidence:** {get_confidence_color(confidence)}\n\n"
            f"**Processing time:** {format_seconds(metrics.get('total_time_sec'))}\n\n"
            f"**Model version:** {model_version}\n\n"
            f"**Cyrillic detection:** {'on' if data.get('cyrillic_detection') else 'off'}\n\n"
            f"**Detected language:** {detected_lang.upper() if detected_lang else 'N/A'}"
        )

        # Fetch boxed image
        doc_id = data.get("doc_id")
        boxed_image = fetch_boxed_image(doc_id) if doc_id else None

        return (
            text,
            summary,
            format_lines(data),
            format_metrics(data),
            data,
            boxed_image,
        )

    except requests.exceptions.Timeout:
        error_msg = (
            f"**Error:** Request timed out after {DEFAULT_TIMEOUT} seconds.\n\n"
            f"The document may be too large or contain many text lines. "
            f"Large historical documents can take several minutes to process.\n\n"
            f"**Troubleshooting:**\n"
            f"- Try with a smaller image\n"
            f"- Check if the HTR API is running properly\n"
            f"- Consider using the CLI for very large batches"
        )
        return (
            "",
            error_msg,
            "",
            "",
            {},
            None,
        )
    except requests.exceptions.RequestException as error:
        error_msg = (
            f"**Error:** API request failed\n\n"
            f"**Details:** {str(error)}\n\n"
            f"**Possible causes:**\n"
            f"- HTR API is not running\n"
            f"- Network connectivity issues\n"
            f"- Invalid image format"
        )
        return (
            "",
            error_msg,
            "",
            "",
            {},
            None,
        )

    except Exception as error:
        error_msg = (
            f"**Error:** Something went wrong\n\n"
            f"**Details:** {str(error)}"
        )
        return (
            "",
            error_msg,
            "",
            "",
            {},
            None,
        )


def format_lines(data):
    lines = data.get("lines", [])

    if not lines:
        return "No line-level results found."

    formatted_lines = []

    for line in lines:
        line_number = line.get("line_number")
        text = line.get("text", "")
        confidence = line.get("recognition_confidence", line.get("confidence", 0))
        formatted_lines.append(
            f"**Line {line_number}:** {text}\n"
            f"&nbsp;&nbsp;&nbsp;&nbsp;Recognition: {get_confidence_color(confidence)}"
        )

    return "\n\n".join(formatted_lines)


def format_metrics(data):
    processing_time_ms = data.get("processing_time_ms")

    if processing_time_ms:
        return (
            f"**Processing time:** {format_seconds(processing_time_ms / 1000)}\n\n"
            f"**Regions detected:** {data.get('regions_detected', 0)}\n\n"
            f"**Preprocessing:** {data.get('preprocessing_method', 'N/A')}"
        )

    return "No metrics found."


available_profiles = get_languages()
PROFILES = {p["code"]: p for p in available_profiles}
default_language = "finnish" if "finnish" in PROFILES else available_profiles[0]["code"]


with gr.Blocks(title="Text Recognition by ArchXAI") as demo:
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
                <h1>Text Recognition by ArchXAI</h1>
                <p>
                    Transform images of handwritten or typewritten documents into digital text using AI-powered HTR and OCR. The ArchXAI system automatically detects text regions and transcribes their content while preserving the natural reading order of the document.
                </p>
                <p>
                    Note: Currently, the system supports single-page image files only. PDFs and multi-page documents are not supported.
                </p>
            </div>
        </div>
        """
    )

    # =============================================================================
    # TABS
    # =============================================================================
    with gr.Tabs() as tabs:
        # -------------------------------------------------------------------------
        # Tab 1: About (default visible)
        # -------------------------------------------------------------------------
        with gr.Tab("About", id="about"):
            gr.HTML(
                f"""
                <div style="padding: 20px; max-width: 800px; margin: 0 auto;">
                    <h2 style="margin-bottom: 20px;">About This Demo</h2>
                    
                    <p style="font-size: 15px; line-height: 1.6; margin-bottom: 20px;">
                        This public demo provides access to different <strong>text recognition models</strong> 
                        for historical documents. You can select a model based on the language and type of document 
                        you want to process.
                    </p>
                    
                    <h3 style="margin-top: 30px; margin-bottom: 15px;">Supported Languages</h3>
                    <p style="font-size: 15px;">
                        Recognition models are available for:
                    </p>
                    <ul style="line-height: 1.8; font-size: 15px;">
                        <li>Finnish</li>
                        <li>Swedish</li>
                        <li>Estonian</li>
                        <li>Latvian</li>
                        <li>Russian (Cyrillic)</li>
                    </ul>
                    <p style="font-size: 15px;">
                        A general handwritten recognition model is also available.
                    </p>
                    
                    <h3 style="margin-top: 30px; margin-bottom: 15px;">⚠️ Important Notice</h3>
                    <div style="background: rgba(249, 115, 22, 0.15); border: 1px solid #f97316; border-radius: 8px; padding: 20px; margin-bottom: 20px;">
                        <p style="font-size: 15px; line-height: 1.6; margin: 0;">
                            <strong>This is a public demo environment.</strong><br><br>
                            <strong>Do NOT upload:</strong>
                        </p>
                        <ul style="line-height: 1.8; font-size: 15px; margin-top: 10px;">
                            <li>Personal documents containing sensitive information</li>
                            <li>Private or confidential records</li>
                            <li>Documents with restricted or classified content</li>
                            <li>Any material that should not be shared publicly</li>
                        </ul>
                        <p style="font-size: 15px; margin-top: 15px; margin-bottom: 0;">
                            All uploaded images are stored for undefined time for demonstration purposes. 
                            Only upload images that you have permission to process.
                        </p>
                    </div>
                </div>
                """
            )

            # Main call to action
            with gr.Row():
                try_recognition_button = gr.Button(
                    "Try Text Recognition →",
                    variant="primary",
                    elem_id="try-recognition-button",
                )

            gr.HTML(
            f"""
            <div style="padding: 0 20px 20px; max-width: 800px; margin: 0 auto;">
                <div style="margin-top: 20px; border-top: 1px solid #334155; text-align: center;">
                    <h3 style="margin-top: 30px; margin-bottom: 10px;">About the ArchXAI Project</h3>
                    <p style="font-size: 15px; line-height: 1.6;">
                        ArchXAI is a research project focused on developing AI tools for digitizing and analyzing 
                        historical documents.
                    </p>
                    <div style="text-align: center; margin-top: 10px;">
                        <a href="{ARCHXAI_WEBSITE}" target="_blank">
                            Learn More About ArchXAI
                        </a>
                    </div>
                    <p style="font-size: 14px; margin-top: 10px;">
                        This demo is part of the Central Baltic Programme project ArchXAI
                    </p>
                </div>
            </div>
            """
            )

            with gr.Accordion(
                "Accessibility statement",
                open=False,
                elem_classes=["accessibility-statement"],
            ):
                gr.Markdown(accessibility_statement)

        # -------------------------------------------------------------------------
        # Tab 2: Text Recognition
        # -------------------------------------------------------------------------
        with gr.Tab("Text Recognition", id="recognition"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes=["htr-panel"]):
                    image_input = gr.Image(
                        type="filepath",
                        label="Upload image",
                    )

                    language_input = gr.Dropdown(
                        choices=language_choices(available_profiles),
                        value=default_language,
                        label="Language and model",
                        elem_classes=["dark-dropdown"],
                    )

                    with gr.Accordion("Model info", open=False):
                        language_info = gr.Markdown(language_details(default_language))

                    with gr.Accordion("Advanced Settings", open=False):
                        cyrillic_input = gr.Checkbox(
                            label="Also detect Cyrillic lines",
                            **{k: v for k, v in cyrillic_checkbox_state(default_language).items()
                            if k in ("value", "interactive", "info")},
                        )

                        language_input.change(
                            fn=on_language_change,
                            inputs=language_input,
                            outputs=[language_info, cyrillic_input],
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
                    
                    # Info text about processing time
                    gr.HTML(
                        """
                        <div style="margin-top: 10px; padding: 10px; background: rgba(37, 99, 235, 0.1); border-radius: 8px; font-size: 12px; color: #94a3b8;">
                            <strong>Note:</strong> Processing large historical documents with many text lines 
                            can take several minutes. Please be patient while the AI analyzes your document.
                        </div>
                        """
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
                with gr.Row():
                    with gr.Column(scale=1):
                        lines_output = gr.Markdown(
                            label="Lines",
                        )
                    with gr.Column(scale=1):
                        boxed_image_output = gr.Image(
                            label="Boxed Image",
                            elem_classes=["boxed-image-display"],
                            interactive=False,
                        )

            with gr.Accordion("Metrics", open=False):
                metrics_output = gr.Markdown(
                    label="Processing metrics",
                )

            with gr.Accordion("Raw API response", open=False):
                raw_output = gr.JSON(
                    label="Raw JSON",
                )

            with gr.Accordion(
                "Accessibility statement",
                open=False,
                elem_classes=["accessibility-statement"],
            ):
                gr.Markdown(accessibility_statement)

            submit_button.click(
                fn=process_image,
                inputs=[
                    image_input,
                    language_input,
                    cyrillic_input,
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
                    boxed_image_output,
                ],
            )

    try_recognition_button.click(
        fn=lambda: gr.update(selected="recognition"),
        inputs=None,
        outputs=[tabs],
    )

demo.launch(
    theme=gr.themes.Ocean(),
    css=get_css_with_theme(),
    server_name="0.0.0.0",
    #share=True, #If you want a temporary public link, uncomment this
    #root_path="/htr/", Uncomment when running behind a reverse proxy with a subpath (e.g., /htr/)
)

