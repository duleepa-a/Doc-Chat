import hashlib
from pathlib import Path
from typing import Dict, List

import gradio as gr

from config import constants
from utils.logging import logger

APP_DIR = Path(__file__).resolve().parent
EXAMPLES = {
    "Google 2024 Environmental Report": {
        "question": "Retrieve the data center PUE efficiency values in Singapore 2nd facility in 2019 and 2022. Also retrieve regional average CFE in Asia pacific in 2023",
        "file_paths": ["examples/google-2024-environmental-report.pdf"],
    },
    "DeepSeek-R1 Technical Report": {
        "question": "Summarize DeepSeek-R1 model's performance evaluation on all coding tasks against OpenAI o1-mini model",
        "file_paths": ["examples/DeepSeek Technical Report.pdf"],
    },
}

HEADER = """
<header class="brand-bar">
    <div class="brand">
        <span class="brand-icon" aria-hidden="true"></span>
        <span>DocChat</span>
    </div>
    <a class="example-link" href="#examples">Try an example <span aria-hidden="true">↘</span></a>
</header>
<section class="hero" aria-labelledby="page-title">
    <div class="hero-copy">
        <h1 id="page-title">Find answers in<br>your documents.</h1>
        <p>Ask a question about your files and check how well the documents support the answer.</p>
    </div>
    <div class="hero-art" aria-hidden="true">
        <div class="hero-orbit"></div>
        <div class="hero-sheet hero-sheet-back"><i></i><i></i><i></i></div>
        <div class="hero-sheet hero-sheet-front"><span></span><i></i><i></i><i></i></div>
        <div class="hero-check">✓</div>
        <span class="hero-spark hero-spark-top">✦</span>
        <span class="hero-spark hero-spark-bottom">✦</span>
    </div>
</section>
"""

ANSWER_EMPTY = """
<div class="result-empty">
    <span class="empty-icon" aria-hidden="true"></span>
    <strong>No answer yet</strong>
    <p>Upload a document or load an example, then ask a question.</p>
</div>
"""

VERIFICATION_EMPTY = """
<div class="result-empty">
    <span class="empty-icon" aria-hidden="true"></span>
    <strong>No verification report yet</strong>
    <p>The report appears here when DocChat has an answer to check.</p>
</div>
"""

# Gradio scopes Blocks CSS to the inner content, so the outer mobile padding
# needs a rule in the document head.
MOBILE_LAYOUT = """
<style>
    @media (max-width: 560px) {
        gradio-app .gradio-container.fill_width {
            padding-inline: 0 !important;
        }
        gradio-app .gradio-container.fill_width .main {
            padding-inline: 16px;
        }
    }
</style>
"""


def build_demo(processor, retriever_builder, workflow):
    theme = gr.themes.Soft(
        primary_hue="violet",
        neutral_hue="slate",
        font=["Inter", "Segoe UI", "sans-serif"],
    )
    css = (APP_DIR / "styles.css").read_text(encoding="utf-8")

    with gr.Blocks(theme=theme, title="DocChat", css=css, head=MOBILE_LAYOUT, fill_width=True) as demo:
        gr.HTML(HEADER, elem_id="docchat-header")
        session_state = gr.State({"file_hashes": frozenset(), "retriever": None})

        with gr.Row(elem_id="workspace"):
            with gr.Column(min_width=0, elem_id="question-panel", elem_classes="workspace-panel"):
                gr.Markdown("## Ask your documents", elem_classes="panel-heading")

                gr.Markdown("### Documents", elem_classes="field-heading")
                files = gr.Files(
                    label="Documents",
                    show_label=False,
                    file_types=constants.ALLOWED_TYPES,
                    elem_id="document-upload",
                )
                file_formats = ", ".join(ext[1:].upper() for ext in constants.ALLOWED_TYPES)
                gr.Markdown(f"Supported formats · {file_formats}", elem_classes="field-hint")

                question = gr.Textbox(
                    label="Your question",
                    placeholder="What would you like to find out?",
                    lines=3,
                    elem_id="question-input",
                )
                submit_btn = gr.Button("Ask question", variant="primary", elem_id="ask-button")

                with gr.Column(min_width=0, elem_id="examples"):
                    gr.Markdown("### Sample documents", elem_classes="example-heading")
                    with gr.Row(elem_classes="example-controls"):
                        example_dropdown = gr.Dropdown(
                            label="Example document",
                            show_label=False,
                            choices=list(EXAMPLES),
                            value=next(iter(EXAMPLES)),
                            min_width=0,
                            elem_id="example-select",
                        )
                        load_example_btn = gr.Button("Load", scale=0, min_width=68, elem_id="load-example")

            with gr.Column(min_width=0, elem_id="results-panel", elem_classes="workspace-panel"):
                gr.Markdown("## Results", elem_classes="panel-heading")
                with gr.Tabs(elem_id="result-tabs"):
                    with gr.Tab("Answer"):
                        answer_output = gr.Markdown(
                            ANSWER_EMPTY,
                            elem_classes="result-content",
                        )
                    with gr.Tab("Verification report"):
                        verification_output = gr.Markdown(
                            VERIFICATION_EMPTY,
                            line_breaks=True,
                            elem_classes="result-content",
                        )

        def load_example(example_key: str):
            if example_key not in EXAMPLES:
                raise gr.Error("Choose an example to load.")

            example = EXAMPLES[example_key]
            paths = [APP_DIR / path for path in example["file_paths"]]
            for path in paths:
                if not path.is_file():
                    logger.warning("Example file not found: {}", path)
                    raise gr.Error("This example document is unavailable.")

            return [str(path) for path in paths], example["question"]

        load_example_btn.click(
            fn=load_example,
            inputs=example_dropdown,
            outputs=[files, question],
            show_progress="minimal",
        )

        def process_question(
            question_text: str, uploaded_files: List, state: Dict, progress=gr.Progress()
        ):
            """Answer a question using a cached retriever when possible."""
            if not question_text or not question_text.strip():
                raise gr.Error("Enter a question before submitting.")
            if not uploaded_files:
                raise gr.Error("Upload a document or load an example before submitting.")

            try:
                progress(0, desc="Checking documents")
                current_hashes = _get_file_hashes(uploaded_files)
                if state["retriever"] is None or current_hashes != state["file_hashes"]:
                    progress(0.25, desc="Preparing documents")
                    logger.info("Processing new or changed documents")
                    chunks = processor.process(uploaded_files)
                    retriever = retriever_builder.build_hybrid_retriever(chunks)
                    state.update({"file_hashes": current_hashes, "retriever": retriever})

                progress(0.5, desc="Finding and verifying the answer")
                result = workflow.full_pipeline(
                    question=question_text,
                    retriever=state["retriever"],
                )
            except ValueError as exc:
                logger.error("Processing error: {}", exc)
                raise gr.Error(str(exc)) from exc
            except Exception as exc:
                logger.exception("Processing error")
                raise gr.Error("DocChat couldn’t complete the request. Please try again.") from exc

            answer = result["draft_answer"] or "DocChat couldn’t find an answer in these documents."
            report = result["verification_report"] or "No verification report was generated for this answer."
            return answer, report, state

        submit_btn.click(
            fn=process_question,
            inputs=[question, files, session_state],
            outputs=[answer_output, verification_output, session_state],
        )

    return demo


def main():
    from agents.workflow import AgentWorkflow
    from document_processor.file_handler import DocumentProcessor
    from retriever.builder import RetrieverBuilder

    demo = build_demo(DocumentProcessor(), RetrieverBuilder(), AgentWorkflow())
    demo.launch(server_name="127.0.0.1", server_port=5000, share=True)


def _get_file_hashes(uploaded_files: List) -> frozenset:
    """Generate SHA-256 hashes for uploaded files."""
    hashes = set()
    for file in uploaded_files:
        with open(file.name, "rb") as f:
            hashes.add(hashlib.sha256(f.read()).hexdigest())
    return frozenset(hashes)


if __name__ == "__main__":
    main()
