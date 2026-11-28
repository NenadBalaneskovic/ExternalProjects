"""
This file provides centralized logging configuration for the GMX Email Downloader application.
It ensures consistent log formatting and supports logging to both a file and the console.
Additionally, a custom handler is provided to display logs in the GUI QTextEdit widget.
"""

import logging


def setup_logger(log_file="gmx_mail_downloader.log"):
    """
    Sets up the global logger with both file and console handlers.

    Args:
        log_file (str): The name of the log file where logs will be written.

    Returns:
        logging.Logger: Configured logger instance. 
    """
    # Create a logger instance
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)  # Log all levels: DEBUG and above

    # File handler (writes logs to a file with UTF-8 encoding)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # Include DEBUG logs in the file
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_formatter)

    # Stream handler (outputs logs to the console)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)  # Include INFO logs and above in the console
    stream_formatter = logging.Formatter("%(levelname)s - %(message)s")
    stream_handler.setFormatter(stream_formatter)

    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


class QTextEditHandler(logging.Handler):
    """
    A custom logging handler that sends log messages to a QTextEdit widget in the GUI.

    Attributes:
        text_edit (QTextEdit): The QTextEdit widget to display log messages.
    """
    def __init__(self, text_edit):
        """
        Initializes the QTextEdit logging handler.

        Args:
            text_edit (QTextEdit): The QTextEdit widget to send log messages to.
        """
        super().__init__()
        self.text_edit = text_edit

    def emit(self, record):
        """
        Handles the emission of a log record by appending it to the QTextEdit widget.

        Args:
            record (logging.LogRecord): The log record to process.
        """
        try:
            msg = self.format(record)
            self.text_edit.append(msg)
            self.text_edit.ensureCursorVisible()  # Auto-scroll to the latest log
        except Exception as e:
            print(f"Error updating QTextEdit with log: {e}")
