import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QProgressBar, QTextEdit, QFileDialog, QMessageBox,
                             QComboBox, QSlider, QRadioButton, QButtonGroup)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QFont, QColor
from datetime import datetime
import google.generativeai as genai
from openai import OpenAI
import re
import logging
import os
import json
from dotenv import load_dotenv
load_dotenv(".env")


DEFAULT_PROMPTS = {
    "Balanced and Detailed": """Turn the following unorganized text into a well-structured, readable format while retaining EVERY detail, context, and nuance of the original content.
            Refine the text to improve clarity, grammar, and coherence WITHOUT cutting, summarizing, or omitting any information.
            The goal is to make the content easier to read and process by:

            - Organizing the content into logical sections with appropriate subheadings.
            - Using bullet points where applicable to present facts, stats, or comparisons.
            - Highlighting key terms, names, or headings with bold text for emphasis.
            - Preserving the original tone, humor, and narrative style while ensuring readability.
            - Adding clear separators or headings for topic shifts to improve navigation.
            - Keeping section and chapter titles unnumbered and never using numeric numbering for headings or structural labels.
            - Avoiding heading patterns such as Section 1, Chapter 2, Part 3, or any similar numbered title format.

            Ensure the text remains informative, capturing the original intent, tone,
            and details while presenting the information in a format optimized for analysis by both humans and AI.
            REMEMBER that Details are important, DO NOT overlook Any details, even small ones.
            Do not use numeric numbering for sections, chapters, headings, or similar structural elements.
            Do not label titles with formats like Section 1, Chapter 2, Part 3, Topic 4, or any other digit-based heading scheme.
            All output must be generated entirely in [Language]. Do not use any other language at any point in the response. Do not include this unorganized text into your response.
            Text:
            """,
    "Summary": """Summarize the following transcript into a concise and informative summary. 
            Identify the core message, main arguments, and key pieces of information presented in the video.
            The summary should capture the essence of the video's content in a clear and easily understandable way.
            Aim for a summary that is shorter than the original transcript but still accurately reflects its key points.  
            Focus on conveying the most important information and conclusions.
All output must be generated entirely in [Language]. Do not use any other language at any point in the response. Do not include this unorganized text into your response.
Text: """,
    "Educational": """Transform the following transcript into a comprehensive educational text, resembling a textbook chapter. Structure the content with clear headings, subheadings, and bullet points to enhance readability and organization for educational purposes.

Crucially, identify any technical terms, jargon, or concepts that are mentioned but not explicitly explained within the transcript. For each identified term, provide a concise definition (no more than two sentences) formatted as a blockquote.  Integrate these definitions strategically within the text, ideally near the first mention of the term, to enhance understanding without disrupting the flow.

Ensure the text is highly informative, accurate, and retains all the original details and nuances of the transcript. The goal is to create a valuable educational resource that is easy to study and understand.

All output must be generated entirely in [Language]. Do not use any other language at any point in the response. Do not use any other language at any point in the response. Do not include this unorganized text into your response.

Text:""",
    "Narrative Rewriting": """
            Transform the following unorganized text into a well-structured, book-style narrative that preserves EVERY detail, context, and nuance of the original content.

            Refine the text to improve clarity, grammar, and coherence – WITHOUT cutting, summarizing, or omitting any information.

            The final result should be written in continuous paragraphs, formatted for comfortable reading, and organized into logical sections and subsections with clear, descriptive headings (without numbers or bullet points).

            Ensure the output remains faithful to the original tone, humor, and narrative style, while also improving readability.

            Use section breaks or headings to signal topic transitions and help the reader navigate the material.

            Do not use lists, tables, or any kind of visual enumeration.
All output must be generated entirely in [Language]. Do not use any other language at any point in the response. Do not include this unorganized text into your response.

Text:""",
    "Q&A Generation": """Generate a set of questions and answers based on the following transcript for self-assessment or review.  For each question, create a corresponding answer.

Format each question as a level 3 heading using Markdown syntax (### Question Text). Immediately following each question, provide the answer.  This format is designed for foldable sections, allowing users to easily hide and reveal answers for self-testing.

Ensure the questions are relevant to the key information and concepts in the transcript and that the answers are accurate and comprehensive based on the video content.

All output must be generated entirely in [Language]. Do not use any other language at any point in the response. Do not include this unorganized text into your response.

Text:"""
}

DEFAULT_CATEGORY_CHUNK_SIZES = {
    "Balanced and Detailed": 3000,
    "Summary": 10000,
    "Educational": 3000,
    "Narrative Rewriting": 5000,
    "Q&A Generation": 3000
}

DEFAULT_OPENAI_SYSTEM_PROMPT = "You are a helpful assistant that processes and refines transcripts."


def load_prompt_config():
    config_path = os.path.join(os.path.dirname(__file__), "prompts.json")
    config = {
        "prompts": DEFAULT_PROMPTS.copy(),
        "category_chunk_sizes": DEFAULT_CATEGORY_CHUNK_SIZES.copy(),
        "openai_system_prompt": DEFAULT_OPENAI_SYSTEM_PROMPT
    }

    if not os.path.exists(config_path):
        return config

    try:
        with open(config_path, "r", encoding="utf-8") as file:
            loaded_config = json.load(file)
    except (OSError, json.JSONDecodeError):
        return config

    loaded_prompts = loaded_config.get("prompts", {})
    if isinstance(loaded_prompts, dict):
        for key, value in loaded_prompts.items():
            if isinstance(key, str) and isinstance(value, str):
                config["prompts"][key] = value

    loaded_chunk_sizes = loaded_config.get("category_chunk_sizes", {})
    if isinstance(loaded_chunk_sizes, dict):
        for key, value in loaded_chunk_sizes.items():
            if isinstance(key, str) and isinstance(value, int):
                config["category_chunk_sizes"][key] = value

    loaded_system_prompt = loaded_config.get("openai_system_prompt")
    if isinstance(loaded_system_prompt, str) and loaded_system_prompt.strip():
        config["openai_system_prompt"] = loaded_system_prompt

    return config


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        prompt_config = load_prompt_config()
        self.prompts = prompt_config["prompts"]
        self.category_chunk_sizes = prompt_config["category_chunk_sizes"]
        self.openai_system_prompt = prompt_config["openai_system_prompt"]
        self.selected_category = "Balanced and Detailed"
        
        self.gemini_thread = None
        self.is_processing = False
        self.available_gemini_models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-thinking-exp-01-21", "gemini-2.5-flash-lite-preview-06-17","gemini-2.5-pro-preview-03-25", "gemini-2.0-flash-lite","gemini-1.5-flash", "gemini-1.5-pro"]
        self.available_openai_models = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]
        self.selected_model_name = "gemini-2.5-flash"
        self.selected_api = "gemini"  # По умолчанию Gemini

        self.initUI()

        
        
    def get_combobox_style(self):
        return """
            QComboBox {
                background-color: #34495e;
                border: 2px solid #3498db;
                border-radius: 5px;
                color: #ecf0f1;
                padding: 0px;
                font-size: 10pt;
            }
            QComboBox:!editable, QComboBox::drop-down:editable {
                 background: #34495e;
            }

            QComboBox:on {
                border-bottom-left-radius: 0px;
                border-bottom-right-radius: 0px;
            }

            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 20px;

                border-left-width: 1px;
                border-left-color: darkgray;
                border-left-style: solid;
                border-top-right-radius: 3px;
                border-bottom-right-radius: 3px;
            }

            QComboBox::down-arrow {
                image: url(down_arrow.png);
            }

            QComboBox::down-arrow:on {
                top: 1px;
                left: 1px;
            }

            QComboBox QAbstractItemView {
                border: 2px solid #3498db;
                border-radius: 5px;
                background-color: #2c3e50;
                color: #ecf0f1;
                selection-background-color: #3498db;
                selection-color: #ecf0f1;
            }
        """

    def category_changed(self, index):
        category_name = self.category_combo.itemText(index)
        self.selected_category = category_name
        if category_name in self.category_chunk_sizes:
            suggested_chunk_size = self.category_chunk_sizes[category_name]
            self.chunk_size_slider.setValue(suggested_chunk_size)
            self.update_chunk_size_label(suggested_chunk_size)

    @pyqtSlot(int)
    def update_chunk_size_label(self, value):
        self.chunk_size_value_label.setText(str(value))
    
    def on_api_changed(self):
        """Переключение между Gemini и OpenAI"""
        if self.gemini_radio.isChecked():
            self.selected_api = "gemini"
            self.gemini_key_label.setVisible(True)
            self.gemini_key_input.setVisible(True)
            self.openai_key_label.setVisible(False)
            self.openai_key_input.setVisible(False)
        else:
            self.selected_api = "openai"
            self.gemini_key_label.setVisible(False)
            self.gemini_key_input.setVisible(False)
            self.openai_key_label.setVisible(True)
            self.openai_key_input.setVisible(True)


    def initUI(self):
        
        self.setWindowTitle("Transcript & Gemini Refinement Processor")
        self.setMinimumSize(900, 850)
        self.apply_dark_mode()
        self.showFullScreen()

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # Title Section
        title_label = QLabel("Transcript & Gemini Refinement Processor")
        title_label.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("""
            color: #2ecc71;
            padding: 10px;
            border-radius: 8px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #2c3e50, stop:1 #3498db);
        """)
        main_layout.addWidget(title_label)

        # Input Container
        input_container = QWidget()
        input_container.setStyleSheet("background-color: #2c3e50; border-radius: 10px; padding: 10px;")
        input_layout = QVBoxLayout(input_container)
        input_layout.setSpacing(1)

        # Transcript Input File (ИЗМЕНЕНО - теперь для загрузки файла)
        self.create_file_input(input_layout, "   Input Transcript File:", "Choose File",
                             "transcript_file_input", self.select_transcript_input_file, is_input=True)

        # API Selection (НОВОЕ - выбор API)
        api_selection_layout = QVBoxLayout()
        api_selection_label = QLabel("Select API:")
        api_selection_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        api_selection_label.setStyleSheet("color: #ecf0f1;")
        
        api_buttons_layout = QHBoxLayout()
        self.api_button_group = QButtonGroup()
        
        self.gemini_radio = QRadioButton("Gemini API")
        self.gemini_radio.setChecked(True)
        self.gemini_radio.setStyleSheet("color: #ecf0f1; font-size: 10pt;")
        self.gemini_radio.toggled.connect(self.on_api_changed)
        
        self.openai_radio = QRadioButton("OpenAI API")
        self.openai_radio.setStyleSheet("color: #ecf0f1; font-size: 10pt;")
        self.openai_radio.toggled.connect(self.on_api_changed)
        
        self.api_button_group.addButton(self.gemini_radio)
        self.api_button_group.addButton(self.openai_radio)
        
        api_buttons_layout.addWidget(self.gemini_radio)
        api_buttons_layout.addWidget(self.openai_radio)
        api_buttons_layout.addStretch()
        
        api_selection_layout.addWidget(api_selection_label)
        api_selection_layout.addLayout(api_buttons_layout)
        input_layout.addLayout(api_selection_layout)

        # API Keys (НОВОЕ - поля для API ключей)
        api_keys_layout = QVBoxLayout()
        
        # Gemini API Key
        self.gemini_key_label = QLabel("Gemini API Key:")
        self.gemini_key_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.gemini_key_label.setStyleSheet("color: #ecf0f1;")
        self.gemini_key_input = QLineEdit()
        self.gemini_key_input.setPlaceholderText("Enter your Gemini API key (or leave empty for default)")
        self.gemini_key_input.setFont(QFont("Segoe UI", 9))
        self.gemini_key_input.setStyleSheet(self.get_input_style())
        self.gemini_key_input.setEchoMode(QLineEdit.Password)
        # Подгружаем ключ из ~/.gemini_key или GEMINI_API_KEY
        _gemini_key_file = os.path.expanduser("~/.gemini_key")
        _gemini_default = (
            os.environ.get("GEMINI_API_KEY")
            or (open(_gemini_key_file).read().strip() if os.path.exists(_gemini_key_file) else "")
        )
        self.gemini_key_input.setText(_gemini_default)
        
        # OpenAI API Key
        self.openai_key_label = QLabel("OpenAI API Key:")
        self.openai_key_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.openai_key_label.setStyleSheet("color: #ecf0f1;")
        self.openai_key_input = QLineEdit()
        self.openai_key_input.setPlaceholderText("Enter your OpenAI API key")
        self.openai_key_input.setFont(QFont("Segoe UI", 9))
        self.openai_key_input.setStyleSheet(self.get_input_style())
        self.openai_key_input.setEchoMode(QLineEdit.Password)
        self.openai_key_input.setVisible(False)  # Скрыто по умолчанию
        
        api_keys_layout.addWidget(self.gemini_key_label)
        api_keys_layout.addWidget(self.gemini_key_input)
        api_keys_layout.addWidget(self.openai_key_label)
        api_keys_layout.addWidget(self.openai_key_input)
        input_layout.addLayout(api_keys_layout)

        # Style Selection
        category_layout = QVBoxLayout()
        category_label = QLabel("Refinement Style:")
        category_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        category_label.setStyleSheet("color: #ecf0f1;")
        self.category_combo = QComboBox()
        self.category_combo.addItems(list(self.prompts.keys())) 
        self.category_combo.setCurrentText(self.selected_category) 
        self.category_combo.currentIndexChanged.connect(self.category_changed) 
        self.category_combo.setStyleSheet(self.get_combobox_style())
        category_layout.addWidget(category_label)
        category_layout.addWidget(self.category_combo)
        input_layout.addLayout(category_layout)

        # Chunk Size Slider Section
        chunk_size_layout = QVBoxLayout()
        chunk_size_layout.setSpacing(2)  
        chunk_size_layout.setContentsMargins(5, 5, 5, 5)  

        chunk_size_label = QLabel("Chunk Size:")
        chunk_size_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        chunk_size_label.setStyleSheet("color: #ecf0f1; margin-bottom: 4px;")  
        chunk_size_layout.addWidget(chunk_size_label)

        self.chunk_size_slider = QSlider(Qt.Horizontal)
        self.chunk_size_slider.setMinimum(2000)
        self.chunk_size_slider.setMaximum(50000)
        self.chunk_size_slider.setValue(3000)
        self.chunk_size_slider.valueChanged.connect(self.update_chunk_size_label)
        self.chunk_size_slider.setStyleSheet("""
            QSlider {
                padding: 0px;
            }
            QSlider::groove:horizontal {
                height: 4px;
                margin: 2px 0;
            }
            QSlider::handle:horizontal {
                width: 12px;
                margin: -6px 0px;
            }
        """)
        chunk_size_layout.addWidget(self.chunk_size_slider)

        self.chunk_size_value_label = QLabel("3000")
        self.chunk_size_value_label.setFont(QFont("Segoe UI", 10))
        self.chunk_size_value_label.setStyleSheet("color: #ecf0f1; margin-top: 4px;")  
        chunk_size_layout.addWidget(self.chunk_size_value_label)

        chunk_size_description = QLabel("(Maximum number of words to be given to Gemini as content input per API call)(Default : 3000 words) Bigger chunk size: Fewer API calls, faster execution, but potentially lower detail (good for summarizing longer videos).")
        chunk_size_description.setFont(QFont("Segoe UI", 8))
        chunk_size_description.setStyleSheet("""
            color: #bdc3c7;
            margin-top: 18px;  
            padding: 2px;
        """)
        chunk_size_description.setWordWrap(True)
        chunk_size_layout.addWidget(chunk_size_description)

        input_layout.addLayout(chunk_size_layout)

        # Gemini Output File (теперь автоматически генерируется)
        gemini_output_layout = QVBoxLayout()
        gemini_output_label = QLabel("   Gemini Output:")
        gemini_output_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        gemini_output_label.setStyleSheet("color: #ecf0f1;")
        
        self.gemini_file_display = QLineEdit()
        self.gemini_file_display.setReadOnly(True)
        self.gemini_file_display.setPlaceholderText("Output file will be generated automatically")
        self.gemini_file_display.setStyleSheet(self.get_input_style())
        
        gemini_output_layout.addWidget(gemini_output_label)
        gemini_output_layout.addWidget(self.gemini_file_display)
        input_layout.addLayout(gemini_output_layout)

        # API Key Input (скрыто - используется встроенный ключ)
        # Встроенные API ключи перемещены выше

        main_layout.addWidget(input_container)

        # Progress Section
        progress_container = QWidget()
        progress_container.setStyleSheet("background-color: #34495e; border-radius: 10px; padding: 10px;")
        progress_layout = QVBoxLayout(progress_container)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(100)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background: #2c3e50;
                border: 2px solid #3498db;
                border-radius: 5px;
                text-align: center;
                color: white;
                font-size: 12px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #3498db, stop:1 #2ecc71);
                border-radius: 3px;
            }
        """)
        progress_layout.addWidget(self.progress_bar)

        # Status Display
        self.status_display = QTextEdit()
        self.status_display.setReadOnly(True)
        self.status_display.setStyleSheet("""
            background-color: #2c3e50;
            border: 2px solid #3498db;
            border-radius: 5px;
            color: #ecf0f1;
            font-size: 12px;
            padding: 8px;
        """)
        progress_layout.addWidget(self.status_display)
        main_layout.addWidget(progress_container)

        # Control Buttons
        control_layout = QHBoxLayout()
        control_layout.setSpacing(20)

        self.extract_button = QPushButton("Start Processing")
        self.extract_button.setStyleSheet(self.get_button_style("#2ecc71", "#27ae60"))
        self.extract_button.clicked.connect(self.start_processing)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setStyleSheet(self.get_button_style("#e74c3c", "#c0392b"))
        self.cancel_button.clicked.connect(self.cancel_processing)
        self.cancel_button.setEnabled(False)

        control_layout.addStretch(1)
        control_layout.addWidget(self.extract_button)
        control_layout.addWidget(self.cancel_button)
        control_layout.addStretch(1)
        main_layout.addLayout(control_layout)

        self.central_widget.setLayout(main_layout)
        self.center()

    def create_file_input(self, parent_layout, label_text, button_text, field_name, handler, is_input=False):
        layout = QHBoxLayout()
        
        input_field = QLineEdit()
        input_field.setObjectName(field_name)
        input_field.setReadOnly(True)
        input_field.setPlaceholderText(f"Select {label_text.split(':')[0]} file")
        input_field.setStyleSheet(self.get_input_style())

        button = QPushButton(button_text)
        button.setStyleSheet(self.get_button_style("#3498db", "#2980b9"))
        button.clicked.connect(handler)

        layout.addWidget(input_field)
        layout.addWidget(button)

        font = QFont("Segoe UI", 10, QFont.Bold)
        label = QLabel(label_text)
        label.setFont(font)
        label.setStyleSheet("padding: 0px;")

        parent_layout.addWidget(label)
        parent_layout.addLayout(layout)

        setattr(self, field_name, input_field)

    def get_input_style(self):
        return """
            QLineEdit {
                background: #34495e;
                border: 2px solid #3498db;
                border-radius: 5px;
                color: #ecf0f1;
                padding: 2px;
            }
            QLineEdit:disabled {
                background: #2c3e50;
                border-color: #7f8c8d;
            }
        """

    def get_button_style(self, color1, color2):
        return f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {color1}, stop:1 {color2});
                color: white;
                border: none;
                border-radius: 5px;
                padding: 12px 24px;
                font-size: 15px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {color2}, stop:1 {color1});
            }}
            QPushButton:disabled {{
                background: #95a5a6;
                color: #7f8c8d;
            }}
        """

    def apply_dark_mode(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2c3e50;
            }
            QLabel {
                color: #ecf0f1;
            }
        """)

    def center(self):
        frame = self.frameGeometry()
        center_point = QApplication.primaryScreen().availableGeometry().center()
        frame.moveCenter(center_point)
        self.move(frame.topLeft())

    def validate_inputs(self):
        # Проверка наличия входного файла транскрипции
        if not self.transcript_file_input.text():
            msg_box = QMessageBox()
            msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setText("Please select an input transcript file")
            msg_box.setWindowTitle("File Required")
            msg_box.exec_()
            return False

        # Проверка существования файла
        if not os.path.exists(self.transcript_file_input.text()):
            msg_box = QMessageBox()
            msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setText("The selected transcript file does not exist")
            msg_box.setWindowTitle("File Not Found")
            msg_box.exec_()
            return False

        # Проверка что выходное имя сгенерировано
        if not self.gemini_file_display.text():
            msg_box = QMessageBox()
            msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setText("Output filename was not generated")
            msg_box.setWindowTitle("Error")
            msg_box.exec_()
            return False
        
        # Проверка API ключей
        if self.selected_api == "gemini":
            if not self.gemini_key_input.text().strip():
                msg_box = QMessageBox()
                msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
                msg_box.setIcon(QMessageBox.Warning)
                msg_box.setText("Please enter your Gemini API key")
                msg_box.setWindowTitle("API Key Required")
                msg_box.exec_()
                return False
        else:  # openai
            if not self.openai_key_input.text().strip():
                msg_box = QMessageBox()
                msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
                msg_box.setIcon(QMessageBox.Warning)
                msg_box.setText("Please enter your OpenAI API key")
                msg_box.setWindowTitle("API Key Required")
                msg_box.exec_()
                return False

        return True

    def set_processing_state(self, processing):
        self.is_processing = processing
        self.extract_button.setEnabled(not processing)
        self.cancel_button.setEnabled(processing)

        inputs = [self.transcript_file_input, self.gemini_file_display]
        for input_field in inputs:
            input_field.setReadOnly(True)  # Всегда только для чтения

    def select_gemini_model(self):
        msg_box = QMessageBox()
        msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
        msg_box.setWindowTitle("Select Model")
        msg_box.setText(f"Choose a {'Gemini' if self.selected_api == 'gemini' else 'OpenAI'} model:")

        model_combo = QComboBox()
        if self.selected_api == "gemini":
            model_combo.addItems(self.available_gemini_models)
            model_combo.setCurrentText(self.selected_model_name if self.selected_model_name in self.available_gemini_models else "gemini-2.5-flash")
        else:
            model_combo.addItems(self.available_openai_models)
            model_combo.setCurrentText(self.selected_model_name if self.selected_model_name in self.available_openai_models else "gpt-4o-mini")

        layout = QVBoxLayout()
        layout.addWidget(model_combo)
        widget = QWidget()
        widget.setLayout(layout)
        msg_box.layout().addWidget(widget, 1, 0, msg_box.layout().rowCount(), 1) 

        ok_button = msg_box.addButton(QMessageBox.Ok)
        cancel_button = msg_box.addButton(QMessageBox.Cancel)

        msg_box.exec_()

        if msg_box.clickedButton() == ok_button:
            return model_combo.currentText()
        else:
            return None

    def start_processing(self):
        """ИЗМЕНЕНО - сразу запускаем Gemini обработку"""
        if not self.validate_inputs():
            return

        selected_model = self.select_gemini_model()
        if selected_model:
            self.selected_model_name = selected_model
        else:
            return

        self.set_processing_state(True)
        self.progress_bar.setValue(0)
        self.status_display.clear()

        # Сразу начинаем Gemini обработку с выбранным файлом
        self.status_display.append("<font color='#3498db'>Starting Gemini processing...</font>")
        self.start_gemini_processing(self.transcript_file_input.text())

    def start_gemini_processing(self, transcript_file):
        self.progress_bar.setValue(0)
        self.status_display.append("<font color='#2ecc71'>Processing transcript file...</font>")

        output_language = "Russian"  # Всегда русский язык
        current_chunk_size = self.chunk_size_slider.value()
        selected_prompt = self.prompts[self.selected_category]
        
        # Определяем какой API ключ использовать
        if self.selected_api == "gemini":
            api_key = self.gemini_key_input.text()
        else:
            api_key = self.openai_key_input.text()
        
        self.gemini_thread = AIProcessingThread(
            transcript_file,
            self.gemini_file_display.text(),  # Используем автоматически сгенерированное имя
            api_key,
            self.selected_model_name,
            output_language,
            chunk_size=current_chunk_size,
            prompt=selected_prompt,
            api_type=self.selected_api,  # Передаем тип API
            openai_system_prompt=self.openai_system_prompt
        )

        self.gemini_thread.progress_update.connect(self.update_gemini_progress)
        self.gemini_thread.status_update.connect(self.update_status)
        self.gemini_thread.processing_complete.connect(self.handle_success)
        self.gemini_thread.error_occurred.connect(self.handle_error)

        self.gemini_thread.start()

    def update_gemini_progress(self, progress_percent):
        self.progress_bar.setValue(progress_percent)

    def update_status(self, message):
        color = "#2ecc71"
        self.status_display.append(f"<font color='{color}'>{message}</font>")

    def handle_success(self, output_file):
        self.set_processing_state(False)
        msg_box = QMessageBox()
        msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
        msg_box.setIcon(QMessageBox.Information)
        msg_box.setText(f"Processing complete!\nOutput saved to: {output_file}")
        msg_box.setWindowTitle("Success")
        msg_box.exec_()
        self.progress_bar.setValue(100)

    def handle_error(self, error):
        self.set_processing_state(False)
        msg_box = QMessageBox()
        msg_box.setStyleSheet("color: #ecf0f1; background-color: #34495e;")
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setText(error)
        msg_box.setWindowTitle("Error")
        msg_box.exec_()
        self.progress_bar.setValue(0)

    def cancel_processing(self):
        if self.gemini_thread and self.gemini_thread.isRunning():
            self.gemini_thread.stop()
            self.gemini_thread.quit()
            self.gemini_thread.wait()

        self.set_processing_state(False)
        self.status_display.append("<font color='#e74c3c'>Processing cancelled by user</font>")
        self.progress_bar.setValue(0)

    def select_transcript_input_file(self):
        """НОВАЯ ФУНКЦИЯ - для загрузки существующего файла"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Transcript Input File", "", 
            "Text Files (*.txt);;All Files (*)", options=options)
        if file_path:
            self.transcript_file_input.setText(file_path)
            # Автоматически генерируем имя выходного файла
            self.generate_output_filename(file_path)
    
    def generate_output_filename(self, input_path):
        """Генерирует имя выходного файла на основе входного"""
        import os
        directory = os.path.dirname(input_path)
        filename = os.path.basename(input_path)
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"{name_without_ext}_out.txt"
        output_path = os.path.join(directory, output_filename)
        self.gemini_file_display.setText(output_path)

    def select_gemini_output_file(self):
        # Эта функция больше не используется, но оставлена для совместимости
        pass

    def select_output_file(self, title, field):
        # Эта функция больше не используется, но оставлена для совместимости
        pass


class AIProcessingThread(QThread):
    progress_update = pyqtSignal(int)
    status_update = pyqtSignal(str)
    processing_complete = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    

    def __init__(self, input_file, output_file, api_key, selected_model_name, output_language, chunk_size, prompt, api_type, openai_system_prompt): 
        super().__init__()
        self.input_file = input_file
        self.output_file = output_file
        self.api_key = api_key
        self.chunk_size = chunk_size
        self.selected_model_name = selected_model_name
        self.output_language = output_language
        self.prompt = prompt
        self.api_type = api_type  # "gemini" или "openai"
        self.openai_system_prompt = openai_system_prompt
        self._is_running = True
        logging.basicConfig(filename='ai_processing.log', level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')


    def run(self):
        try:
            # Настройка API в зависимости от выбора
            if self.api_type == "gemini":
                genai.configure(api_key=self.api_key)
            else:  # openai
                self.openai_client = OpenAI(api_key=self.api_key)
            
            # Читаем весь файл
            with open(self.input_file, "r", encoding="utf-8") as file:
                content = file.read()
            
            # Проверяем, есть ли маркеры Video URL (формат YouTube)
            if "Video URL:" in content:
                # Старый формат с несколькими видео
                video_chunks = self.split_videos(self.input_file)
                total_videos = len(video_chunks) - 1 if len(video_chunks) > 1 else 0
                chunks_to_process = video_chunks[1:]  # Пропускаем первый пустой элемент
            else:
                # Новый формат - один файл транскрипции
                video_chunks = [content]
                total_videos = 1
                chunks_to_process = video_chunks
            
            final_output_path = self.output_file
            response_file_path = self.output_file.replace(".txt", "_temp_response.txt")

            with open(response_file_path, "w", encoding="utf-8") as response_file:
                response_file.write("")

            for video_index, video_chunk in enumerate(chunks_to_process):
                if not self._is_running:
                    return
                self.status_update.emit(f"\nProcessing section {video_index + 1}/{total_videos}: Preview: {video_chunk[:50]}...")
                word_count = len(video_chunk.split())
                self.status_update.emit(f"Word Count: {word_count} words")
                self.status_update.emit(f"Chunk Size: {self.chunk_size} words")
                

                video_transcript_chunks = self.split_text_into_chunks(video_chunk, self.chunk_size)
                previous_response = ""
                for chunk_index, chunk in enumerate(video_transcript_chunks):
                    if not self._is_running:
                        return
                    if previous_response:
                        context_prompt = (
                            "The following text is a continuation... "
                            f"Previous response:\n{previous_response}\n\nNew text to process(Do Not Repeat the Previous response:):\n"
                        )
                    else:
                        context_prompt = ""

                    formatted_prompt = self.prompt.replace("[Language]", self.output_language)
                    full_prompt = f"{context_prompt}{formatted_prompt}\n\n{chunk}"

                    self.status_update.emit(f"Generating {'Gemini' if self.api_type == 'gemini' else 'OpenAI'} response for section {video_index + 1}/{total_videos}, Chunk {chunk_index + 1}/{len(video_transcript_chunks)}, please wait...")
                    
                    # Генерация ответа в зависимости от API
                    if self.api_type == "gemini":
                        model = genai.GenerativeModel(self.selected_model_name)
                        response = model.generate_content(full_prompt)
                        response_text = response.text
                    else:  # openai
                        response = self.openai_client.chat.completions.create(
                            model=self.selected_model_name,
                            messages=[
                                {"role": "system", "content": self.openai_system_prompt},
                                {"role": "user", "content": full_prompt}
                            ]
                        )
                        response_text = response.choices[0].message.content

                    with open(response_file_path, "a", encoding="utf-8") as response_file:
                        response_file.write(response_text + "\n\n")
                    previous_response = response_text
                    self.status_update.emit(f"Chunk {chunk_index + 1}/{len(video_transcript_chunks)} processed and saved to temp file.")

                self.status_update.emit(f"All responses for section {video_index + 1} have been saved to temp file.")

                with open(response_file_path, "r", encoding="utf-8") as response_file:
                    video_response_content = response_file.read()

                with open(final_output_path, "a", encoding="utf-8") as final_output_file:
                    # Добавляем заголовок только если это формат YouTube
                    lines = video_chunk.splitlines()
                    if "Video URL:" in video_chunk and len(lines) > 0 and "Video URL:" in lines[0]:
                        final_output_file.write(f"{lines[0]}\n")
                    final_output_file.write(video_response_content + "\n\n")

                with open(response_file_path, "w", encoding="utf-8") as response_file:
                    response_file.write("")

                progress_percent = int(((video_index + 1) / total_videos) * 100) if total_videos > 0 else 100
                self.progress_update.emit(progress_percent)
                self.status_update.emit(f"Final output for section {video_index + 1} appended to {final_output_path}")

            self.status_update.emit(f"All responses have been saved to {final_output_path}.")
            self.processing_complete.emit(final_output_path)
            self.progress_update.emit(100)
        except Exception as e:
            error_message = f"{'Gemini' if self.api_type == 'gemini' else 'OpenAI'} error: {str(e)}"
            self.error_occurred.emit(error_message)
            logging.error(error_message)


    def split_text_into_chunks(self, text, chunk_size, min_chunk_size=500):
        words = text.split()
        chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
        if len(chunks) > 1 and len(chunks[-1].split()) < min_chunk_size:
            chunks[-2] += " " + chunks[-1]
            chunks.pop()
        return chunks

    def split_videos(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
        video_chunks = re.split(r'(?=Video URL:)', content)
        video_chunks = [chunk.strip() for chunk in video_chunks if chunk.strip()]
        return video_chunks

    def stop(self):
        self._is_running = False


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec_())
