"""
This file contains global constants, settings, and configuration values 
for the GMX Email Downloader application. It centralizes configurable elements 
to enhance maintainability and reusability.
"""

# General settings
APP_NAME = "GMX Email Downloader"
APP_VERSION = "1.0"
AUTHOR = "Dr. rer. nat. Nenad Balaneskovic"
EMAIL = "balaneskovic@gmx.net"
GITHUB_LINK = "https://github.com/NenadBalaneskovic" 

# IMAP server configuration
IMAP_SERVER = "imap.gmx.com"
IMAP_PORT = 993

# Log file
LOG_FILE = "gmx_mail_downloader.log"

# Required packages for the project
REQUIRED_PACKAGES = [
    "PyQt5",
    "pdfkit",
    "pypdf2",
    "unidecode",
    "lxml",
    "reportlab",
    "bs4",
    "matplotlib"
]

# Default paths for resources
ICON_PATH = "icon.ico"

# Progress bar settings
PROGRESS_BAR_MIN = 0  # Minimum value for the progress bar
PROGRESS_BAR_MAX = 100  # Default maximum value (updated dynamically)

# Documentation text for the "About" section
ABOUT_TEXT = f"""
<b>{APP_NAME} v{APP_VERSION} (March 2025)</b><br>
Author: {AUTHOR}<br>
E-Mail: <a href="mailto:{EMAIL}">{EMAIL}</a><br>
GitHub: <a href="{GITHUB_LINK}">{GITHUB_LINK}</a>
"""

