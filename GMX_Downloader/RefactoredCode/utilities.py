import os
import sys
import subprocess
import logging


def install_package(package):
    """
    Installs a missing Python package using pip.

    Args:
        package (str): The name of the package to install.

    Returns:
        None
    """ 
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        logging.info(f"Successfully installed the package: {package}")
    except subprocess.SubprocessError as e:
        logging.error(f"Error installing the package {package}: {e}")


def sanitize_filepath(filepath):
    """
    Sanitizes a file path by replacing invalid characters and trimming whitespace.

    Args:
        filepath (str): The original file path to sanitize.

    Returns:
        str: A sanitized version of the file path.
    """
    logging.info("Sanitizing the file path.")
    invalid_chars = ['<', '>', ':', '"', '/', '\\', '|', '?', '*', '!', '<-', '->']
    for char in invalid_chars:
        filepath = filepath.replace(char, '_')
    sanitized_path = filepath.strip()
    logging.info(f"Sanitized file path: {sanitized_path}")
    return sanitized_path


def resource_path(relative_path):
    """
    Generates an absolute path for a resource file, compatible with PyInstaller.

    Args:
        relative_path (str): The relative path of the resource file.

    Returns:
        str: The absolute path to the resource file.
    """
    logging.info("Generating the absolute path for the resource.")
    try:
        base_path = sys._MEIPASS  # For PyInstaller temporary folder
    except AttributeError:
        base_path = os.path.abspath(".")
    absolute_path = os.path.join(base_path, relative_path)
    logging.info(f"Resource path: {absolute_path}")
    return absolute_path


# List of required packages for the project
required_packages = [
    "PyQt5", "pdfkit", "pypdf2", "unidecode", "lxml",
    "reportlab", "bs4", "matplotlib"
]

def check_and_install_packages():
    """
    Checks if all required packages are installed. Installs missing packages automatically.

    Returns:
        None
    """
    logging.info("Checking and installing required packages.")
    for package in required_packages:
        try:
            __import__(package)
            logging.info(f"Package already installed: {package}")
        except ImportError:
            logging.warning(f"Package not found: {package}. Installing...")
            install_package(package)
