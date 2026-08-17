from pathlib import Path
import base64
import gradio as gr
import requests


BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "styles.css"

API_BASE_URL = "http://localhost:8081"
PROCESS_URL = f"{API_BASE_URL}/process"
LANGUAGES_URL = f"{API_BASE_URL}/languages"
LOGO_PATH = BASE_DIR / "logo.png"


def image_to_base64(path):
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    return encoded

def get_languages():
    try:
        response = requests.get(LANGUAGES_URL, timeout=10)
        response.raise_for_status()

        data = response.json()
        languages = data.get("available_languages", [])

        if not languages:
            return ["estonian", "finnish", "latvian", "swedish"]

        return languages

    except requests.exceptions.RequestException as error:
        print(f"Could not fetch languages from API: {error}")
        return ["estonian", "finnish", "latvian", "swedish"]


def format_percentage(value):
    if isinstance(value, (int, float)):
        return f"{value:.2%}"

    return "Not available"


def format_seconds(value):
    if isinstance(value, (int, float)):
        return f"{value:.2f} seconds"

    return "Not available"


def format_number(value):
    if isinstance(value, (int, float)):
        return f"{value:.2f}"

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
        total_time = metrics.get("total_time")
        model_version = data.get("model_version", "Not available")

        summary = (
            f"Status: {data.get('status', 'unknown')}\n"
            f"Confidence: {format_percentage(confidence)}\n"
            f"Processing time: {format_seconds(total_time)}\n"
            f"Model version: {model_version}"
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
            f"API request failed:\n{error}",
            "",
            "",
            {},
        )

    except Exception as error:
        return (
            "",
            f"Something went wrong:\n{error}",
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
        detection_confidence = line.get("detection_confidence")
        recognition_confidence = line.get("recognition_confidence")

        formatted_lines.append(
            f"Line {line_number}: {text}\n"
            f"Detection confidence: {format_percentage(detection_confidence)}, "
            f"Recognition confidence: {format_percentage(recognition_confidence)}"
        )

    return "\n\n".join(formatted_lines)


def format_metrics(data):
    metrics = data.get("metrics", {})

    if not metrics:
        return "No metrics found."

    total_time = metrics.get("total_time")
    det_time = metrics.get("det_time")
    rec_time = metrics.get("rec_time")
    lines_per_sec = metrics.get("lines_per_sec")
    avg_conf = metrics.get("avg_conf")

    return (
        f"Total time: {format_seconds(total_time)}\n"
        f"Detection time: {format_seconds(det_time)}\n"
        f"Recognition time: {format_seconds(rec_time)}\n"
        f"Lines per second: {format_number(lines_per_sec)}\n"
        f"Average confidence: {format_percentage(avg_conf)}"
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

            summary_output = gr.Textbox(
                label="Summary",
                lines=5,
                elem_classes=["summary-output"],
            )

    with gr.Accordion("Line-level results", open=False):
        lines_output = gr.Textbox(
            label="Lines",
            lines=15,
        )

    with gr.Accordion("Metrics", open=False):
        metrics_output = gr.Textbox(
            label="Processing metrics",
            lines=6,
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
    css_paths=[CSS_PATH],
    server_name="0.0.0.0",
)
