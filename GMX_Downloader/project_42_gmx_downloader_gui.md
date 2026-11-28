# Project 42: GMX-Downloader-GUI v1.0

![logo](icon.png)

## 1. Executive Summary
**GMX-Downloader-GUI v1.0** is a standalone, native Python desktop application built with `Tkinter` that provides an intuitive graphical user interface (GUI) for archiving, parsing, and deduplicating email folders from GMX accounts over secure IMAP (`IMAP4_SSL`). Designed to eliminate the risks of accidental email deletion or account suspension caused by overly aggressive IMAP sync loops, the tool uses strictly **read-only** server operations (`SELECT ... readonly=True`) alongside local persistent storage (`imap_seen.json`).

Developed in an iterative, test-driven manner and compiled into a standalone Windows executable (`GMX_Downloader_v1_0.exe`) via `PyInstaller`, the application enables users to reliably back up emails in plain text (`.txt`), full raw RFC 822 source (`.eml`), and native attachments, while automatically classifying email intent and generating structured summary manifests.

---

## 2. Project Objectives & Core Requirements

![fig0](GMX_Downloader_GUI_Sketch.png)

* **Safe, Read-Only IMAP Synchronization:** Connect to `imap.gmx.net` (Port `993`) without modifying server-side flags (`\Seen` remains untouched) or deleting server emails.
* **Intelligent Deduplication:** Track downloaded Message-IDs locally in `imap_seen.json` so subsequent runs only fetch new messages, while offering an optional toggle to ignore the cache for full re-downloads.
* **Multi-Format Archiving:**
  * Clean UTF-8 `.txt` summaries containing metadata headers (`From`, `To`, `Date`, `Subject`, `Message-ID`), sanitized plain-text bodies (with HTML fallback stripping), and a manifest of extracted attachments.
  * Complete raw `.eml` files preserving exact MIME structures, headers, and attachments for forensic or email-client import compatibility.
  * Direct extraction of all MIME attachments into a dedicated `attachments/` subfolder with automatic filename collision handling (`_1`, `_2`, etc.).
* **Automated Intent Classification & Reporting:** Categorize incoming messages by subject keywords (`Unsubscribe`, `Login-Code`, `Password-Reset`, `Confirmation`, `Newsletter`, `Shipping`, `Invoice`, `General`) and generate a run-level `summary_YYYYMMDD_HHMMSS.txt` report.
* **Responsive Desktop GUI:** Provide a clean dark-themed Tkinter interface featuring credential persistence (`.env`), dynamic folder discovery (`LIST`), real-time progress bars, live scrolling status logs, and a one-click output folder launcher.
* **Zero-Dependency Distribution:** Package the Python application into a single-file Windows `.exe` executable for non-technical end users.

---

## 3. System Architecture & Technical Stack

| Component | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.x | Core application runtime |
| **GUI Framework** | `tkinter` / `tkinter.ttk` / `scrolledtext` | Native desktop UI, progress tracking, themed widgets (`clam`) |
| **Concurrency** | `threading` (`daemon=True`) + `root.after()` | Non-blocking background IMAP worker thread with thread-safe UI updates |
| **Mail Protocol** | `imaplib` (`IMAP4_SSL`) | Encrypted IMAP communication with `imap.gmx.net:993` |
| **MIME Parsing** | `email` (`BytesParser`, `policy.default`, `decode_header`) | Decoding RFC 2047 headers, multipart payloads, HTML stripping, and attachment extraction |
| **Configuration** | `python-dotenv` (`load_dotenv`, `set_key`) | Persistent local storage of `GMX_USER` and `GMX_PASS` in `.env` |
| **State Tracking** | `json` (`imap_seen.json`) | Local deduplication registry mapping `Message-ID` to metadata |
| **Packaging** | `PyInstaller` (`--onefile --windowed`) | Compiling Python source and dependencies into `GMX_Downloader_v1_0.exe` |

### Application Workflow Architecture
```text
+-------------------------------------------------------------------+
|                     Tkinter GUI (Main Thread)                     |
|  - Credentials (.env)   - Folder Dropdown   - Options & Limits    |
|  - Progress Bar         - Live Log Output   - Open Folder Button  |
+---------------------------------+---------------------------------+
                                  | Starts Daemon Worker Thread
                                  v
+-------------------------------------------------------------------+
|                   IMAP Worker (Background Thread)                 |
|  1. Connect via IMAP4_SSL (imap.gmx.net:993) & Authenticate       |
|  2. Select target folder (readonly=True) & search ALL UIDs        |
|  3. Filter against local `imap_seen.json` (unless disabled)       |
|  4. Fetch RFC822 payload -> Parse Headers, Body & Attachments     |
|  5. Classify Intent & Save `.txt`, `.eml`, and `attachments/`     |
|  6. Update `imap_seen.json` & write `summary_<timestamp>.txt`     |
+-------------------------------------------------------------------+
```

![fig1](Figures/GUI_Downloader.PNG)

---

## 4. Key Features & Implementation Details

### 4.1 Thread-Safe GUI & User Experience (`GMX_Downloader_v1_0.py`)
* **Modern Dark Theme:** Configured using `ttk.Style().theme_use("clam")` with a custom dark slate palette (`#1e1e2e` background, `#2a2a3e` input fields, `#4f8ef7` primary accent).
* **Credential Management:** Automatically loads `GMX_USER` and `GMX_PASS` from a local `.env` file on startup. Users can toggle password visibility (`Show`) and save updated credentials directly back to `.env`.
* **Dynamic Folder Discovery:** Clicking **Load Folders** connects to the GMX server, parses IMAP `LIST` responses (handling both quoted and unquoted folder names and stripping flags), and populates the folder selection `Combobox` (defaulting to `INBOX`).
* **Responsive Concurrency:** All network I/O runs inside a background `threading.Thread(..., daemon=True)`. Every UI update (progress bar increments, status labels, log entries, and completion dialogs) is marshaled safely back to the main thread via `self.root.after(0, ...)`.

### 4.2 MIME Parsing & Content Sanitization
* **Header Decoding:** `decode_mime_words()` processes multi-part RFC 2047 encoded headers (`=?utf-8?Q?...?=`, `=?iso-8859-1?B?...?=`) with graceful fallback to UTF-8/Latin-1 replacement characters.
* **Body Extraction (`extract_body_and_attachments`):**
  * Prioritizes `text/plain` parts not marked as attachments.
  * If only `text/html` is available, strips `<script>` and `<style>` blocks, converts `<br>` and `</p>` tags to newlines, removes remaining HTML tags, decodes HTML entities (`html.unescape`), and collapses excessive blank lines.
* **Attachment Extraction:** Iterates through MIME parts where `Content-Disposition` is `attachment` or a filename is present, sanitizes filenames against OS-illegal characters (`<>:"/\|?*`), and resolves duplicate filenames by appending incremental counters (`file_1.pdf`, `file_2.pdf`).

### 4.3 Deduplication & File Naming Convention
* **Consistent Naming:** Saved files follow the pattern `YYYY-MM-DD_HH-MM_<Sanitized_Subject>_<Short_MessageID_Hash>.txt` (and `.eml`), capped at 80 characters for path safety across Windows file systems.
* **Persistent Cache (`imap_seen.json`):** Stores a JSON dictionary keyed by the email's `Message-ID` header (or a fallback UID hash if missing), recording `subject`, `from`, `date`, `folder`, `saved_at`, and `file`.
* **Cache Override:** Checking *"Ignore seen cache (re-download all)"* bypasses the lookup while still updating the cache with the latest metadata.

### 4.4 Automated Email Categorization & Run Summary
Each processed email is tagged via `classify_email(subject)` into one of eight categories (`Unsubscribe`, `Login-Code`, `Password-Reset`, `Confirmation`, `Newsletter`, `Shipping`, `Invoice`, `General`). At the end of a run, the tool outputs a timestamped manifest (`summary_YYYYMMDD_HHMMSS.txt`) detailing:
* Run timestamp, source folder, processed email count, and total attachments saved.
* Category distribution breakdown.
* Chronological index of every archived email (Sender, Subject, Category, Attachment count, and `.txt` filename).

---

## 5. Development Lifecycle & Problem-Solving Log

### Phase 1: Environment Setup & PyInstaller Deployment
* **Challenge:** Initial attempts to run `pyinstaller` directly from PowerShell failed with `CommandNotFoundException` because the Python `Scripts` directory was not registered in the system `PATH`, and the system required verifying the active Python installation (`py -3`).
* **Resolution:** Invoked PyInstaller directly as a Python module (`python -m PyInstaller --onefile --windowed GMX_Downloader_v1_0.py`), bypassing `PATH` issues and cleanly bundling the application into `dist\GMX_Downloader_v1_0.exe`.
* **Build Hygiene:** Identified and cleaned up intermediate build artifacts (`build/`, `.spec` files) while retaining the standalone executable and runtime configuration (`.env`, `imap_seen.json`).

### Phase 2: IMAP Connection & GMX Security Nuances
* **Challenge:** Understanding why IMAP clients occasionally experience connection refusals or timeouts on GMX accounts.
* **Resolution:** Documented GMX-specific prerequisites—specifically ensuring *"POP3/IMAP retrieval"* is explicitly enabled in the GMX Webmail settings (`Einstellungen -> POP3/IMAP Abruf`) and respecting GMX rate limits by avoiding aggressive polling loops and using single-session batch fetches.

### Phase 3: Iterative Refinement & AI-Assisted Engineering
* **Workflow:** Leveraged multi-model AI collaboration (Claude for core IMAP/MIME parsing robustness and UI layout; Gemini in Antigravity/VS Code for troubleshooting build commands, environment paths, and edge-case testing).
* **Result:** Achieved a clean, well-structured ~625-line single-file Python architecture (`GMX_Downloader_v1_0.py`) with zero external runtime dependencies beyond `python-dotenv`.

---

## 6. Project Directory Structure

```text
GMX-Downloader-GUI-v1.0/
├── GMX_Downloader_v1_0.py       # Main application source code (GUI + IMAP engine)
├── config.py                    # Centralized configuration
├── functions.py                 # Core operational logic for GMX Email Downloader v1.0
├── gui.py                       # Defines a desktop GUI (`QWidget`) as the visual front-end
├── logger.py                    # Centralized logging setup and GUI log sink for **GMX Email Downloader v1.0**
├── main.py                      # Application entry point
├── utilities.py                 # Shared helper functions for **GMX Email Downloader v1.0**
├── requirements.txt             # Pins the exact third-party dependency versions for **GMX Email Downloader v1.0**
├── .env                         # Local credentials (GMX_USER, GMX_PASS) [gitignored]
├── imap_seen.json               # Persistent deduplication database
├── dist/
│   └── GMX_Downloader_v1_0.exe  # Standalone Windows executable
└── gmx_emails/                  # Default output directory
    ├── 2026-04-06_09-12_Invoice_March_a1b2c3d4.txt
    ├── 2026-04-06_09-12_Invoice_March_a1b2c3d4.eml
    ├── summary_20260406_091500.txt
    └── attachments/
        └── Invoice_2026_03.pdf
```

### 6.1. `config.py`

````python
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
````

`config.py` serves as a **centralized configuration and constants module** for **GMX Email Downloader v1.0** (March 2025). By grouping application metadata, network endpoints, file paths, UI bounds, dependency lists, and formatted UI copy in one place, it decouples static parameters from application logic—making updates safer and easier to maintain across modules.

#### 1. Module Docstring & Application Metadata

* **Purpose & Identity:** Defines `APP_NAME` (`"GMX Email Downloader"`), `APP_VERSION` (`"1.0"`), `AUTHOR` (`"Dr. rer. nat. Nenad Balaneskovic"`), `EMAIL`, and `GITHUB_LINK`.
* **Architectural Role:** Centralizes branding and attribution values so they can be reused consistently in window titles, log headers, and dialogs without hardcoding strings across multiple files.

#### 2. IMAP Server Configuration

* `IMAP_SERVER = "imap.gmx.com"` and `IMAP_PORT = 993` establish the target mail server and standard **IMAPS (IMAP over SSL/TLS)** port.
* **Note:** Port `993` implies an encrypted TLS connection at socket/connection setup rather than plain text or `STARTTLS` on port `143`.

#### 3. Logging & Resource Paths

* `LOG_FILE = "gmx_mail_downloader.log"` sets a single local log filename for runtime diagnostics, download tracking, and error reporting.
* `ICON_PATH = "icon.ico"` specifies a relative path to the application icon (typical for Windows desktop GUIs). Because it is relative, runtime behavior can depend on the current working directory unless resolved against the script/bundle directory.

#### 4. Dependency Specification (`REQUIRED_PACKAGES`)

Lists third-party packages expected by the application:

* **GUI:** `PyQt5` (desktop interface framework).
* **Document & PDF Generation / Manipulation:** `pdfkit`, `pypdf2`, `reportlab` (suggesting HTML-to-PDF conversion, PDF reading/merging/splitting, and programmatic PDF creation—likely used when exporting or archiving emails/reports).
* **HTML/XML Parsing & Text Normalization:** `bs4` (BeautifulSoup), `lxml`, `unidecode` (useful for parsing email HTML bodies and sanitizing/transliterating filenames or text).
* **Data Visualization:** `matplotlib` (suggesting optional charts, statistics, or visual summaries).

#### 5. Progress Bar Bounds

* `PROGRESS_BAR_MIN = 0` and `PROGRESS_BAR_MAX = 100` define a standard percentage range for UI progress indicators, with a comment noting that the maximum is updated dynamically at runtime (e.g., to match the number of messages or batches being processed).

#### 6. "About" Dialog Markup (`ABOUT_TEXT`)

* Uses an **f-string** to interpolate `APP_NAME`, `APP_VERSION`, `AUTHOR`, `EMAIL`, and `GITHUB_LINK` into **HTML-formatted text** (`<b>`, `<br>`, `<a href="...">`).
* **Design fit:** Rich text with anchor tags (`mailto:` and `https://`) aligns directly with `PyQt5` widgets (such as `QLabel` or `QMessageBox`) that support rich-text rendering and clickable links.

#### 7. Key Observations & Practical Notes

* **Clean separation of config and logic:** Having constants in one module simplifies version bumps (`"1.0"` → `"1.1"`) and updates to metadata or defaults.
* **Implicit runtime assumptions:** The module declares `REQUIRED_PACKAGES` as a list rather than enforcing checks itself, and uses a relative path (`"icon.ico"`) and a fixed `"March 2025"` release label inside `ABOUT_TEXT`.
* **Security & portability considerations:** None of these values are secrets (credentials are rightly omitted here), though packaging tools (like PyInstaller) often require explicit path resolution for resource files such as `icon.ico` and external binaries (such as `wkhtmltopdf` if `pdfkit` is invoked).

### 6.2. `functions.py`

````python
import os
import logging
import email
import imaplib
from email.parser import BytesParser
from bs4 import BeautifulSoup
from lxml import etree
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

def eml_to_xml(eml_path, xml_path):
    """
    Converts an email file in `.eml` format to an XML file.

    Args:
        eml_path (str): Path to the `.eml` file.
        xml_path (str): Path to save the generated XML file.

    Returns:
        None
    """
    from bs4 import BeautifulSoup
    from lxml import etree

    try:
        with open(eml_path, "rb") as eml_file:
            msg = BytesParser().parse(eml_file)

        root = etree.Element("email")
        
        # Add headers to XML
        headers = etree.SubElement(root, "headers")
        for header, value in msg.items():
            try:
                header_element = etree.SubElement(headers, header)
                header_element.text = str(value)
            except Exception as e:
                logging.error(f"Error processing header '{header}': {e}")
                continue
        
        # Add body to XML
        body = etree.SubElement(root, "body")
        body_text = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() in ["text/plain", "text/html"]:
                    try:
                        text = part.get_payload(decode=True).decode("utf-8")
                    except UnicodeDecodeError:
                        text = part.get_payload(decode=True).decode("latin1")
                    if part.get_content_type() == "text/html":
                        soup = BeautifulSoup(text, "html.parser")
                        text = soup.get_text()
                    body_text += text + "\n"
        else:
            if msg.get_content_type() in ["text/plain", "text/html"]:
                try:
                    text = msg.get_payload(decode=True).decode("utf-8")
                except UnicodeDecodeError:
                    text = msg.get_payload(decode=True).decode("latin1")
                if msg.get_content_type() == "text/html":
                    soup = BeautifulSoup(text, "html.parser")
                    text = soup.get_text()
                body_text += text + "\n"
        
        body.text = body_text.strip()

        # Write XML to file
        tree = etree.ElementTree(root)
        tree.write(xml_path, pretty_print=True, xml_declaration=True, encoding="UTF-8")
        logging.info(f"Successfully created XML file: {xml_path}")

    except Exception as e:
        logging.error(f"Error converting EML to XML: {e}")
        
def xml_to_pdf(xml_path, pdf_path):
    """
    Converts an XML file to a PDF file.

    Args:
        xml_path (str): Path to the XML file.
        pdf_path (str): Path to save the generated PDF file.

    Returns:
        None
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import inch
    from lxml import etree

    try:
        # Create a PDF document
        c = canvas.Canvas(pdf_path, pagesize=A4)
        width, height = A4

        # Parse XML content
        tree = etree.parse(xml_path)
        root = tree.getroot()

        # Extract headers
        headers = root.find("headers")
        header_text = ""
        for header in headers:
            header_text += f"{header.tag}: {header.text}\n"

        # Extract body
        body = root.find("body")
        body_text = body.text if body is not None else ""

        # Combine header and body text
        text = f"{header_text}\n{body_text}"

        # Wrap text to fit within page width
        lines = text.split("\n")
        wrapped_lines = []
        max_width = width - 2 * inch  # 1-inch margins on each side
        for line in lines:
            while len(line) > 0:
                split_index = len(line)
                while c.stringWidth(line[:split_index], "Helvetica", 12) > max_width and split_index > 0:
                    split_index -= 1
                wrapped_lines.append(line[:split_index])
                line = line[split_index:]

        # Write wrapped text to PDF, adding new pages as needed
        y = height - inch  # 1-inch margin from the top
        for wrapped_line in wrapped_lines:
            if y < inch:
                c.showPage()
                y = height - inch
            c.drawString(inch, y, wrapped_line)
            y -= 14  # Move to the next line

        c.save()
        logging.info(f"Successfully created PDF file: {pdf_path}")

    except Exception as e:
        logging.error(f"Error generating PDF from XML: {e}")
        
def load_folders(imap, folderTree, folder_map):
    """
    Loads the folder hierarchy from the IMAP server and updates the folder tree widget.

    Key functionalities:
    - Retrieves the list of folders from the IMAP server.
    - Updates the folder tree widget (`folderTree`) with folder names.
    - Populates the folder mapping dictionary (`folder_map`) to map display names to raw IMAP names.
    - Handles decoding errors and logs issues with folder structure.

    Args:
        imap (imaplib.IMAP4): IMAP connection object.
        folderTree (QTreeWidget): Tree widget to display the folder hierarchy.
        folder_map (dict): Dictionary mapping folder display names to their raw IMAP names.

    Returns:
        None
    """
    try:
        # Ensure IMAP connection is active
        if not imap:
            logging.error("IMAP connection is not initialized. Cannot load folders.")
            QMessageBox.critical(None, "Error", "IMAP connection is not active. Please reconnect.")
            return

        # Request the folder list from the IMAP server
        status, folders = imap.list()
        if status != "OK":
            logging.error("Unable to retrieve folder list from the IMAP server.")
            QMessageBox.critical(None, "Error", "Failed to retrieve folder list from the server.")
            return

        # Clear existing entries in the folder tree and folder map
        folderTree.clear()
        folder_map.clear()

        # Parse and process each folder
        for folder in folders:
            try:
                # Decode folder response
                folder_details = folder.decode().split(' "/" ')
                if len(folder_details) != 2:
                    logging.warning(f"Skipping invalid folder structure: {folder.decode()}")
                    continue

                # Extract raw and display folder names
                raw_folder_name = folder_details[1].strip('"')
                display_folder_name = raw_folder_name  # Can customize display name if needed

                # Add folder to the folder map and tree widget
                folder_map[display_folder_name] = raw_folder_name
                folder_item = QTreeWidgetItem([display_folder_name])
                folderTree.addTopLevelItem(folder_item)

            except Exception as e:
                # Log parsing errors for individual folders
                logging.error(f"Error processing folder entry: {folder}. Details: {e}")

        logging.info("Folder hierarchy successfully loaded and displayed.")
        QMessageBox.information(None, "Success", "Folders loaded successfully!")

    except Exception as e:
        # Log and notify user of high-level errors
        logging.error(f"An error occurred while loading folders: {e}")
        QMessageBox.critical(None, "Error", "An unexpected error occurred while loading folders. Check the logs for details.")


def download_emails(self):
    """
    Downloads emails and their attachments from selected IMAP folders, saving them locally.

    Key functionalities:
    - Ensures a folder is selected in the folder tree.
    - Prompts the user to select a destination folder for saving emails and attachments.
    - Fetches all emails from selected IMAP folders.
    - Saves emails as `.eml` and `.xml` files.
    - Extracts and saves attachments in separate subfolders.
    - Updates a progress bar to indicate the download progress.
    - Logs progress and any errors encountered during the process.
    - Saves email titles in a JSON file.

    Args:
        None (relies on the user's GUI interactions to select folders and save location).

    Returns:
        None
    """
    try:
        # Ensure a folder is selected in the folder tree
        selected_items = self.folderTree.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "No Selection", "Please select at least one folder.")
            return

        # Prompt user to select a folder for saving emails
        save_folder = QFileDialog.getExistingDirectory(self, "Select Save Folder")
        if not save_folder:
            QMessageBox.warning(self, "No Folder Selected", "Please select a folder to save emails.")
            return

        email_counter = 1
        total_emails = 0

        # Calculate the total number of emails for progress bar
        for selected_item in selected_items:
            folder = self.folder_map.get(selected_item.text(0).rstrip(" •"), selected_item.text(0).rstrip(" •"))
            if not folder:
                logging.error(f"Folder mapping not found for: {selected_item.text(0)}")
                continue

            self.imap.select(folder)
            status, messages = self.imap.search(None, "ALL")
            if status == "OK":
                total_emails += len(messages[0].split())
                logging.info(f"Total emails in folder '{folder}': {len(messages[0].split())}")

        self.progressBar.setMaximum(total_emails)
        current_progress = 0

        # Dictionary to store email titles for JSON export
        email_titles = {}

        # Process each selected folder
        for selected_item in selected_items:
            folder = self.folder_map.get(selected_item.text(0).rstrip(" •"), selected_item.text(0).rstrip(" •"))
            if not folder:
                logging.error(f"Folder mapping not found for: {selected_item.text(0)}")
                continue

            self.imap.select(folder)
            status, messages = self.imap.search(None, "ALL")
            if status != "OK":
                logging.error(f"Unable to fetch emails from folder {folder}")
                QMessageBox.critical(self, "Error", f"Unable to fetch emails from folder {folder}.")
                continue

            # Process each email in the folder
            for msg_num in messages[0].split():
                try:
                    logging.info(f"Processing email {msg_num.decode()}")
                    status, msg_data = self.imap.fetch(msg_num, "(RFC822)")
                    if status != "OK":
                        logging.error(f"Unable to fetch email {msg_num.decode()}")
                        continue

                    # Save the email as a .eml file
                    eml_filename = f"Email_{email_counter}.eml"
                    eml_filepath = os.path.join(save_folder, eml_filename)
                    with open(eml_filepath, "wb") as eml_file:
                        eml_file.write(msg_data[0][1])

                    # Save the email as an XML file
                    xml_filename = f"Email_{email_counter}.xml"
                    xml_filepath = os.path.join(save_folder, xml_filename)
                    eml_to_xml(eml_filepath, xml_filepath)

                    # Add the email subject to the JSON dictionary
                    msg = email.message_from_bytes(msg_data[0][1])
                    subject = msg.get("subject", "No Subject")  # Default to "No Subject" if missing
                    email_titles[f"Email_{email_counter}"] = subject

                    # Process attachments
                    email_subfolder = f"Email_{email_counter}_Attachments"
                    email_subfolder_path = os.path.join(save_folder, email_subfolder)
                    os.makedirs(email_subfolder_path, exist_ok=True)

                    for part in msg.walk():
                        if part.get_content_disposition() == 'attachment':
                            attachment_filename = part.get_filename()
                            if not attachment_filename:
                                attachment_filename = f"unknown_attachment_{email_counter}"
                            attachment_filepath = os.path.join(email_subfolder_path, attachment_filename)
                            with open(attachment_filepath, "wb") as attachment_file:
                                attachment_file.write(part.get_payload(decode=True))
                            logging.info(f"Saved attachment: {attachment_filepath}")

                    # Update counters and progress
                    email_counter += 1
                    current_progress += 1
                    self.progressBar.setValue(current_progress)
                    logging.info(f"Progress: {current_progress}/{total_emails}")
                except Exception as e:
                    logging.error(f"Error processing email {msg_num.decode()}: {e}")
                    current_progress += 1  # Ensure progress bar continues
                    self.progressBar.setValue(current_progress)

        # Save email titles to a JSON file
        json_filepath = os.path.join(save_folder, "email_titles.json")
        try:
            import json
            with open(json_filepath, "w", encoding="utf-8") as json_file:
                json.dump(email_titles, json_file, ensure_ascii=False, indent=4)
            logging.info(f"Email titles saved as JSON: {json_filepath}")
        except Exception as e:
            logging.error(f"Error saving email titles as JSON: {e}")

        QMessageBox.information(self, "Success", "Emails and their attachments have been downloaded, and email titles saved as JSON.")
        logging.info("All emails and their attachments have been downloaded and saved.")
    
    except Exception as e:
        logging.error(f"Critical error in download_emails: {e}")
        QMessageBox.critical(self, "Critical Error", "An unexpected error occurred while downloading emails. Check the logs for details.")

def load_stats(self):
    """
    Loads and computes folder statistics such as total emails and unread emails,
    then updates the statistics display and bar plot.

    Key functionalities:
    - Connects to the IMAP server to retrieve email statistics.
    - Calculates the total number of emails and unread emails across all folders.
    - Updates a label to display these statistics in the GUI.
    - Generates a horizontal bar plot showing the number of emails per folder,
      sorted in descending order.

    Returns:
        None
    """
    try:
        total_emails = 0
        unread_emails = 0
        folder_data = {}  # Folder names and email counts for the bar plot

        # Retrieve folder statistics
        status, folders = self.imap.list()
        if status == "OK":
            for folder in folders:
                folder_parts = folder.decode().split(' "/" ')
                if len(folder_parts) == 2:
                    folder_name = folder_parts[1].strip('"')
                    self.imap.select(f'"{folder_name}"')

                    # Total emails in folder
                    status, messages = self.imap.search(None, "ALL")
                    if status == "OK":
                        email_count = len(messages[0].split())
                        total_emails += email_count
                        folder_data[folder_name] = email_count

                    # Unread emails in folder
                    status, messages = self.imap.search(None, "UNSEEN")
                    if status == "OK":
                        unread_emails += len(messages[0].split())

        # Update general stats text
        self.statsText.setText(f"<b>Total Emails: {total_emails} | Unread Emails: {unread_emails}</b>")

        # Update bar plot with tooltips
        self.statsPlot.update_plot(folder_data)

    except Exception as e:
        logging.error(f"Error loading stats: {e}")
        self.statsText.setText("<b>Error: Unable to load stats.</b>")
def convert_to_pdf(self):
    """
    Converts `.eml` files in a user-selected folder to `.pdf` format via an intermediate `.xml` conversion.

    Key functionalities:
    - Prompts the user to select a folder containing `.eml` files.
    - Iterates through the `.eml` files in the selected folder.
    - Converts each `.eml` file to `.xml` using the `eml_to_xml` function.
    - Converts the generated `.xml` file to `.pdf` using the `xml_to_pdf` function.
    - Updates the progress bar to reflect the conversion progress.
    - Logs success or error for each file processed.
    - Notifies the user of the conversion result via a message box.

    Returns:
        None
    """
    save_folder = QFileDialog.getExistingDirectory(self, "Select Folder with .eml Files")
    if not save_folder:
        QMessageBox.warning(self, "No Folder Selected", "Please select a folder with .eml files.")
        return

    eml_files = [f for f in os.listdir(save_folder) if f.endswith('.eml')]
    if not eml_files:
        QMessageBox.warning(self, "No .eml Files Found", "No .eml files were found in the selected folder.")
        return

    self.progressBar.setMaximum(len(eml_files))
    current_progress = 0

    success = True  # Flag to check if all conversions were successful

    for eml_file in eml_files:
        eml_filepath = os.path.join(save_folder, eml_file)
        xml_filepath = os.path.join(save_folder, eml_file.replace('.eml', '.xml'))
        pdf_filepath = os.path.join(save_folder, eml_file.replace('.eml', '.pdf'))

        try:
            logging.info(f"Converting {eml_file} to XML")
            # Convert .eml to .xml
            eml_to_xml(eml_filepath, xml_filepath)
            logging.info(f"Successfully converted {eml_file} to XML")

            logging.info(f"Converting {eml_file} to PDF")
            # Convert .xml to .pdf
            xml_to_pdf(xml_filepath, pdf_filepath)
            logging.info(f"Successfully converted {eml_file} to PDF")

            current_progress += 1
            self.progressBar.setValue(current_progress)
        except Exception as e:
            logging.error(f"Error converting {eml_file} to PDF: {e}")
            success = False

    if success:
        QMessageBox.information(self, "Success", "All emails have been converted to PDFs via XML.")
    else:
        QMessageBox.warning(self, "Error", "Some emails could not be converted to PDFs. Check the log for details.")
def display_emails(self, folder_name):
    """
    Displays the list of emails from a selected folder in the `emailList` widget.

    Key functionalities:
    - Selects the folder on the IMAP server.
    - Fetches all email headers from the selected folder.
    - Displays the subject and email number in the `emailList` widget.
    - Logs any errors that occur during the process.

    Args:
        folder_name (str): The name of the folder to display emails from.

    Returns:
        None
    """
    try:
        # Select the folder
        status, _ = self.imap.select(f'"{folder_name}"')
        if status != "OK":
            logging.error(f"Unable to select folder {folder_name}")
            QMessageBox.critical(self, "Error", f"Unable to select folder {folder_name}.")
            return

        # Search for all emails in the selected folder
        status, messages = self.imap.search(None, "ALL")
        if status == "OK" and messages[0]:  # Ensure messages are found
            self.emailList.clear()  # Clear any previous entries in the email list
            for msg_num in messages[0].split():
                # Fetch email headers
                status, msg_data = self.imap.fetch(msg_num, "(RFC822.HEADER)")
                if status == "OK":
                    msg = email.message_from_bytes(msg_data[0][1])
                    subject = msg.get("subject", "No Subject")  # Default to "No Subject" if empty
                    email_item = QListWidgetItem(f"{msg_num.decode()} - {subject}")
                    self.emailList.addItem(email_item)
                else:
                    logging.warning(f"Failed to fetch email {msg_num.decode()}")
            logging.info(f"Emails displayed for folder: {folder_name}")
        else:
            logging.info(f"No emails found in folder: {folder_name}")
            self.emailList.clear()
            QMessageBox.information(self, "Info", f"No emails found in folder: {folder_name}")
    except Exception as e:
        logging.error(f"Error displaying emails for folder {folder_name}: {e}")
        
def email_selected(self):
    """
    Handles the selection of an email in the `emailList` widget and displays its content
    in the `emailContent` QTextEdit widget.

    Key functionalities:
    - Fetches the full content of the selected email from the IMAP server.
    - Extracts and decodes the email's plain text content.
    - Displays the content in the email viewer widget.
    - Logs errors if the content cannot be fetched or displayed.

    Args:
        None (uses the currently selected item in the `emailList` widget).

    Returns:
        None
    """
    try:
        # Get the selected item from the email list
        selected_item = self.emailList.currentItem()
        if not selected_item:
            self.emailContent.clear()
            return

        # Extract the email number from the selected item
        email_number = selected_item.text().split(" - ")[0]

        # Fetch the full email content from the IMAP server
        status, msg_data = self.imap.fetch(email_number, "(RFC822)")
        if status == "OK":
            # Parse the email content
            msg = email.message_from_bytes(msg_data[0][1])

            # Extract plain text content
            content = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain" and part.get("Content-Disposition") is None:
                        content += part.get_payload(decode=True).decode('utf-8', errors='ignore')
            else:
                content = msg.get_payload(decode=True).decode('utf-8', errors='ignore')

            # Display the content in the QTextEdit widget
            self.emailContent.setPlainText(content)
        else:
            logging.error(f"Unable to fetch the content of email {email_number}")
            self.emailContent.setPlainText("Error: Unable to fetch email content.")
    except Exception as e:
        logging.error(f"Error displaying email content: {e}")
        self.emailContent.setPlainText(f"Error: {e}")
        
def connect_to_gmx(self):
    """
    Connects to the GMX IMAP server using the provided username and password.

    Key functionalities:
    - Establishes a secure connection to the GMX IMAP server.
    - Authenticates the user with their credentials.
    - Notifies the user upon successful connection or provides an error message if authentication fails.
    - Loads folder statistics upon a successful connection.

    Args:
        None (uses `self.username` and `self.password` provided during login).

    Returns:
        None
    """
    try:
        # Initialize an IMAP4_SSL object to securely connect to the GMX server
        self.imap = imaplib.IMAP4_SSL("imap.gmx.com")
        logging.info("Attempting to connect to GMX server...")

        # Log in using the user's credentials
        self.imap.login(self.username, self.password)
        logging.info("Successfully authenticated with GMX server.")

        # Notify the user about the successful connection
        QMessageBox.information(self, "Success", "Connected to GMX successfully!")

        # Load email statistics (e.g., total and unread emails) after connection
        self.load_stats()
    
    except imaplib.IMAP4.error as e:
        # Log authentication failure
        logging.error(f"Authentication failed: {e}")

        # Notify the user about the failure
        QMessageBox.critical(self, "Error", "Authentication failed. Please check your credentials and try again.")
    
    except Exception as e:
        # Catch unexpected errors
        logging.error(f"Unexpected error during connection: {e}")

        # Notify the user about the issue
        QMessageBox.critical(self, "Error", "An unexpected error occurred. Please try again.")
    
    finally:
        # Log and finalize the connection attempt
        logging.info("Connect to GMX attempt completed.")

````

`functions.py` contains the **core operational logic** for **GMX Email Downloader v1.0**. Unlike the configuration module, this file bridges **IMAP email retrieval (`imaplib`, `email`)**, **format conversion (`lxml`, `BeautifulSoup`, `reportlab`)**, **local archiving (`.eml`, `.xml`, `.pdf`, attachments, `email_titles.json`)**, and **PyQt5 UI updates** (`QTreeWidget`, `QListWidget`, `QTextEdit`, `QProgressBar`, `QFileDialog`, `QMessageBox`).

Notably, several functions (`download_emails`, `load_stats`, `convert_to_pdf`, `display_emails`, `email_selected`, `connect_to_gmx`) are written as methods expecting `self` (an instance of the main GUI window/controller), while `eml_to_xml`, `xml_to_pdf`, and `load_folders` are standalone functions.

#### 1. Connection & Mailbox Navigation

* **`connect_to_gmx(self)`:** Opens an encrypted `imaplib.IMAP4_SSL("imap.gmx.com")` session, authenticates with `self.username` and `self.password`, shows feedback via `QMessageBox`, and triggers `self.load_stats()`.
* **`load_folders(imap, folderTree, folder_map)`:** Queries `imap.list()`, splits responses on `' "/" '`, maps display names to raw IMAP folder names in `folder_map`, and populates `folderTree` (`QTreeWidget`).
* **`display_emails(self, folder_name)`:** Selects `folder_name`, searches for `ALL` messages, fetches `RFC822.HEADER` data, extracts each `Subject` (defaulting to `"No Subject"`), and lists `{msg_num} - {subject}` in `self.emailList`.
* **`email_selected(self)`:** Reads the currently selected item in `self.emailList`, parses the message sequence number, fetches the full `RFC822` message, extracts `text/plain` parts without `Content-Disposition`, and displays the text in `self.emailContent`.

#### 2. Downloading & Local Archiving

* **`download_emails(self)`:**
* Verifies folder selection in `self.folderTree` and prompts for a target directory via `QFileDialog.getExistingDirectory`.
* Counts messages across selected folders to configure `self.progressBar` (`setMaximum(total_emails)`).
* For each message (`RFC822`), writes `Email_{n}.eml`, converts it to `Email_{n}.xml` via `eml_to_xml`, records the subject in `email_titles` (saved at the end to `email_titles.json` with UTF-8 encoding), and extracts attachment parts into `Email_{n}_Attachments/`.

#### 3. Format Conversion Pipeline (`.eml` → `.xml` → `.pdf`)

* **`eml_to_xml(eml_path, xml_path)`:** Parses raw `.eml` bytes using `BytesParser`, writes all headers under a `<headers>` XML element, extracts `text/plain` and `text/html` body parts (stripping HTML tags with `BeautifulSoup`), and writes a pretty-printed UTF-8 XML file via `lxml.etree`.
* **`xml_to_pdf(xml_path, pdf_path)`:** Reads the generated XML, concatenates header tags/values and body text, wraps lines to fit A4 pages with 1-inch margins using `canvas.stringWidth(..., "Helvetica", 12)`, and renders pages with `reportlab.pdfgen.canvas`.
* **`convert_to_pdf(self)`:** Lets the user pick a directory of `.eml` files, runs `eml_to_xml` followed by `xml_to_pdf` on each file, advances `self.progressBar`, and summarizes success or partial failure.

#### 4. Mailbox Analytics & Visualization

* **`load_stats(self)`:** Iterates over IMAP folders, counts `ALL` and `UNSEEN` messages to compute `total_emails` and `unread_emails`, updates `self.statsText` with rich HTML text, and passes `{folder_name: email_count}` to `self.statsPlot.update_plot(folder_data)`.

#### 5. Architectural & Implementation Notes

* **Mixed module/class structure:** Six functions expect `self` attributes (`self.imap`, `self.folderTree`, `self.folder_map`, `self.progressBar`, `self.emailList`, `self.emailContent`, `self.statsText`, `self.statsPlot`, `self.username`, `self.password`), implying they are either bound to a `QMainWindow`/`QWidget` class or mixed into one.
* **UI calls inside non-GUI/worker logic:** `QMessageBox` and `QFileDialog` are called directly inside these functions, meaning running them on a background thread without signals/slots could cause Qt threading issues or block the UI during large folder downloads/conversions.
* **Edge cases worth watching:**
* Header names in `eml_to_xml` are used directly as XML tag names (`etree.SubElement(headers, header)`), which can fail if a header name contains characters invalid in XML element tags.
* `email_selected` strips `email_number` via `split(" - ")[0]`, which could break if an email subject itself contains `" - "` before the sequence number (though `split(" - ", 1)` or storing the ID in `Qt.UserRole` would be safer).
* IMAP folder parsing splits on `' "/" '` and quotes folder names with `f'"{folder_name}"'`, which works for standard slash-delimited folders with spaces, though some IMAP servers use different hierarchy delimiters or require escaping quotes/backslashes inside folder names.

### 6.3. `gui.py`

````python
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTextEdit, QPushButton,
    QTreeWidget, QTreeWidgetItem, QListWidget, QMenuBar, QMenu, QAction,
    QProgressBar, QLabel, QMessageBox, QStyleFactory
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon, QPalette, QColor
from utilities import resource_path
from functions import (
    load_folders, display_emails, email_selected, download_emails, 
    convert_to_pdf, connect_to_gmx
)
from logger import QTextEditHandler
import logging


class GMXMailDownloader(QWidget):
    """
    This class defines the GUI for the GMX Email Downloader application.
    Key functionalities:
    - Contains the main window layout and interface components such as buttons, menus, and text views.
    - Includes a menu bar with "File", "Manuals", and "About" options:
        - "File" menu provides actions like Load Folders, Download Emails, XML to PDF, and Close.
        - "Manuals" menu is currently left as a placeholder for future functionality.
        - "About" menu displays a dialog with application information.
    - Implements logging via a QTextEdit widget that updates in real-time using the custom QTextEditHandler.
    - Delegates core functionalities like loading folders, displaying emails, and downloading to separate modules, 
      ensuring modularity and clean separation of concerns.
    """

    def __init__(self):
        super().__init__()
        logging.info("Initializing the GMXMailDownloader GUI...")

        # Initialize QTextEdit for logging display
        self.log_display = QTextEdit(self)
        self.log_display.setReadOnly(True)

        # Set up the main GUI
        self.initUI()

        # Set the application icon (using the .ico file)
        icon_path = resource_path('icon.ico')
        self.setWindowIcon(QIcon(icon_path))

        # Set up logging handler to display logs in QTextEdit
        log_handler = QTextEditHandler(self.log_display)
        log_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logging.getLogger().addHandler(log_handler)
        logging.getLogger().setLevel(logging.DEBUG)

    def initUI(self):
        # Apply Fusion style and custom colors
        QApplication.setStyle(QStyleFactory.create('Fusion'))
        palette = QPalette()
        palette.setColor(QPalette.Window, QColor(0, 122, 204))  # Azure-blue color
        palette.setColor(QPalette.WindowText, Qt.white)  # White text for better contrast
        palette.setColor(QPalette.Base, QColor(240, 240, 240))  # Light grey for widgets
        palette.setColor(QPalette.Text, Qt.black)
        self.setPalette(palette)

        self.setWindowTitle("GMX Email Downloader")
        self.setGeometry(100, 100, 1000, 600)

        # Main layout for the application
        main_layout = QVBoxLayout()

        # Add menu bar
        self.menu_bar = QMenuBar(self)
        self.setup_menu_bar()
        main_layout.setMenuBar(self.menu_bar)

        # Top layout for folder tree and email list
        top_layout = QHBoxLayout()

        # Left layout (Folder tree and buttons)
        left_layout = QVBoxLayout()
        self.folderTree = QTreeWidget()
        self.folderTree.setHeaderLabel("Folders")
        self.folderTree.itemSelectionChanged.connect(lambda: display_emails(self))
        left_layout.addWidget(self.folderTree)

        self.loadFoldersBtn = QPushButton("Load Folders")
        self.loadFoldersBtn.clicked.connect(lambda: load_folders(self))
        left_layout.addWidget(self.loadFoldersBtn)

        self.emailList = QListWidget()
        self.emailList.setSelectionMode(QListWidget.SingleSelection)
        self.emailList.itemSelectionChanged.connect(lambda: email_selected(self))
        left_layout.addWidget(self.emailList)

        self.downloadBtn = QPushButton("Download Emails")
        self.downloadBtn.clicked.connect(lambda: download_emails(self))
        left_layout.addWidget(self.downloadBtn)

        self.convertBtn = QPushButton("Convert to PDF via XML")
        self.convertBtn.clicked.connect(lambda: convert_to_pdf(self))
        left_layout.addWidget(self.convertBtn)

        self.progressBar = QProgressBar(self)
        left_layout.addWidget(self.progressBar)

        top_layout.addLayout(left_layout)

        # Right layout (Log display)
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Logs:"))
        right_layout.addWidget(self.log_display)

        top_layout.addLayout(right_layout)
        main_layout.addLayout(top_layout)

        # Set the layout for the main application window
        self.setLayout(main_layout)

    def setup_menu_bar(self):
        # File menu
        file_menu = QMenu("File", self)
        load_folders_action = QAction("Load Folders", self)
        load_folders_action.triggered.connect(lambda: load_folders(self))
        file_menu.addAction(load_folders_action)

        download_emails_action = QAction("Download Emails", self)
        download_emails_action.triggered.connect(lambda: download_emails(self))
        file_menu.addAction(download_emails_action)

        convert_to_pdf_action = QAction("XML to PDF", self)
        convert_to_pdf_action.triggered.connect(lambda: convert_to_pdf(self))
        file_menu.addAction(convert_to_pdf_action)

        close_action = QAction("Close", self)
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)

        self.menu_bar.addMenu(file_menu)

        # Manuals menu (placeholder)
        manuals_menu = QMenu("Manuals", self)
        self.menu_bar.addMenu(manuals_menu)

        # About menu
        about_menu = QMenu("About", self)
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about_dialog)
        about_menu.addAction(about_action)

        self.menu_bar.addMenu(about_menu)

    def show_about_dialog(self):
        """Displays the About dialog with app information."""
        about_text = """
        <b>GMX Email Downloader v 1.0 (March 2025)</b><br>
        Author: Dr. rer. nat. Nenad Balaneskovic<br>
        E-Mail: <a href="mailto:balaneskovic@gmx.net">balaneskovic@gmx.net</a><br>
        GitHub: <a href="https://github.com/NenadBalaneskovic">github.com/NenadBalaneskovic</a>
        """
        QMessageBox.about(self, "About GMX Email Downloader", about_text)

````

`gui.py` defines **`GMXMailDownloader`**, a `PyQt5` desktop GUI (`QWidget`) that acts as the visual front-end and event-wiring layer for **GMX Email Downloader v1.0**. It sets up the window styling, menu bar, folder/email selection widgets, progress indicator, and real-time log viewer, while delegating mailbox operations and file conversions to functions imported from `functions.py` and path resolution to `utilities.py`.

#### 1. Imports & Module Integrations

* **PyQt5 UI & Styling:** Uses `QWidget`, layout managers (`QVBoxLayout`, `QHBoxLayout`), `QTreeWidget` and `QListWidget` for browsing folders and messages, `QMenuBar`/`QMenu`/`QAction` for top-level menus, `QProgressBar`, `QLabel`, `QMessageBox`, `QStyleFactory`, `QPalette`/`QColor`, and `QIcon`.
* **External Project Modules:**
* `utilities.resource_path`: Resolves resource paths (used for `'icon.ico'`), helping locate assets across working directories or packaged builds.
* `functions`: Imports `load_folders`, `display_emails`, `email_selected`, `download_emails`, `convert_to_pdf`, and `connect_to_gmx`.
* `logger.QTextEditHandler`: Custom logging handler that routes Python `logging` records into a `QTextEdit` widget.

#### 2. Initialization & Live Logging (`__init__`)

* Creates a read-only `QTextEdit` (`self.log_display`) and calls `self.initUI()` to build the interface.
* Loads `'icon.ico'` via `resource_path('icon.ico')` and applies it as the window icon.
* Attaches a `QTextEditHandler` instance to the **root logger** at `logging.DEBUG` level with timestamped formatting (`%(asctime)s - %(levelname)s - %(message)s`), enabling real-time log output inside the GUI.

#### 3. Visual Styling & Window Layout (`initUI`)

* **Theme & Palette:** Applies the cross-platform `'Fusion'` style and customizes `QPalette` colors (azure-blue window background `rgb(0, 122, 204)`, white window text, light grey base `rgb(240, 240, 240)`, and black text).
* **Window Geometry:** Sets the title to `"GMX Email Downloader"` and initial bounds to `(100, 100, 1000, 600)`.
* **Two-Column Split Layout:**
* **Left column (`left_layout`):** Folder hierarchy (`self.folderTree`), `"Load Folders"` button (`self.loadFoldersBtn`), message list (`self.emailList`), `"Download Emails"` button (`self.downloadBtn`), `"Convert to PDF via XML"` button (`self.convertBtn`), and a progress bar (`self.progressBar`).
* **Right column (`right_layout`):** `"Logs:"` label above `self.log_display`.

#### 4. Menu Bar & About Dialog (`setup_menu_bar`, `show_about_dialog`)

* **File Menu:** Wires actions for `"Load Folders"`, `"Download Emails"`, `"XML to PDF"`, and `"Close"` (`self.close`).
* **Manuals Menu:** Present as an empty placeholder `QMenu` for future documentation links/actions.
* **About Menu:** Opens `QMessageBox.about` with hardcoded HTML metadata (author, email, GitHub link, and release label).

#### 5. Architectural & Integration Observations

* **Signal/Function Signature Mismatches to Watch:**
* In `initUI` and `setup_menu_bar`, `lambda: load_folders(self)` is called with only `self`, whereas in `functions.py`, `load_folders(imap, folderTree, folder_map)` expects three separate arguments.
* Similarly, `self.folderTree.itemSelectionChanged.connect(lambda: display_emails(self))` passes only `self`, while `display_emails(self, folder_name)` in `functions.py` expects a `folder_name` argument.


* **Duplicate Entry Points:** Core actions (`Load Folders`, `Download Emails`, `Convert to PDF via XML`) are exposed both as push buttons in the left panel and as menu items under **File**, giving users redundant, convenient access.
* **Duplicated "About" Text:** `show_about_dialog` hardcodes the HTML string directly inside `gui.py` rather than importing `ABOUT_TEXT` from the configuration module, which could cause drift if version or contact info is updated in one place only.
* **Missing Login/Connection Controls in `gui.py`:** Although `connect_to_gmx` is imported in `gui.py`, no username/password fields or connect button are visibly wired up in `initUI` here—suggesting either login happens elsewhere or those UI elements/connections are still being integrated.

### 6.4. `logger.py`

````python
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

````

`logger.py` provides the **centralized logging setup and GUI log sink** for **GMX Email Downloader v1.0**. It configures the root Python `logging` system with multi-destination output—writing detailed UTF-8 logs to disk (`gmx_mail_downloader.log`), concise messages to the console (`INFO` and above), and live formatted entries into a `PyQt5` `QTextEdit` widget via `QTextEditHandler`.

#### 1. Root Logger Configuration (`setup_logger`)

* **Global Logger & Level:** Retrieves the root logger (`logging.getLogger()`) and sets its base level to `logging.DEBUG`, allowing all severity levels (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) to pass through to individual handlers.
* **File Handler (`logging.FileHandler`):**
* Writes to `log_file` (defaulting to `"gmx_mail_downloader.log"`, matching `LOG_FILE` in the config module) using explicit `encoding="utf-8"` so international characters in email subjects, folders, or errors don't trigger encoding errors.
* Captures everything from `DEBUG` upward with timestamped formatting: `"%(asctime)s - %(levelname)s - %(message)s"`.
* **Stream Handler (`logging.StreamHandler`):**
* Outputs to standard stream/console at `logging.INFO` level and above, keeping terminal noise lower than the log file while still surfacing key runtime events.
* Uses a compact format: `"%(levelname)s - %(message)s"`.

#### 2. GUI Log Handler (`QTextEditHandler`)

* **Subclass of `logging.Handler`:** Stores a reference to `self.text_edit` (`QTextEdit`) during `__init__`.
* **`emit(self, record)`:**
* Formats the `LogRecord` using `self.format(record)` (inheriting whatever `logging.Formatter` was attached, such as the timestamped formatter set in `gui.py`).
* Appends the message to `self.text_edit` (`append(msg)`) and calls `ensureCursorVisible()` so the view auto-scrolls as new logs arrive.
* Wraps UI updates in a `try/except` block that falls back to `print(...)` if updating the widget fails—preventing logging errors from crashing the application.

#### 3. Architectural & Implementation Notes

* **How `setup_logger` and `QTextEditHandler` fit together:** `setup_logger()` configures file and console handlers on the root logger, while `gui.py` attaches an additional `QTextEditHandler` instance to the same root logger so live logs appear inside the GUI window.
* **Duplicate handler risk:** Because `setup_logger` and `gui.py` both call `logging.getLogger().addHandler(...)` without checking for existing handlers, calling `setup_logger()` more than once in the same process could attach duplicate file or console handlers and repeat log lines.
* **Thread-safety consideration in `PyQt5`:** Calling `self.text_edit.append(...)` directly inside `emit()` works reliably on the main GUI thread, but if logging is ever triggered from a worker thread (`QThread` or `threading.Thread`), mutating a `QTextEdit` directly can be unsafe unless routed through a Qt signal/slot.

### 6.5. `main.py`

````python
"""
This is the main entry point for the GMX Email Downloader application. 
It initializes the GUI and starts the PyQt application.
"""

import sys
import logging
from PyQt5.QtWidgets import QApplication
from gui import GMXMailDownloader
from logger import setup_logger

def main():
    """
    Initializes and starts the GMX Email Downloader application.

    - Sets up global logging.
    - Launches the GUI application.
    - Cleans up resources upon exit.
    """
    try:
        # Initialize the application
        app = QApplication(sys.argv)

        # Set up logging
        setup_logger()
        logging.info("Starting GMX Email Downloader...")

        # Create and show the main GUI window
        main_window = GMXMailDownloader()
        main_window.show()

        # Execute the application event loop
        sys.exit(app.exec_())

    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
    finally:
        app = None  # Clean up the application

# Run the application if this file is executed directly
if __name__ == "__main__":
    main()

````

`main.py` is the **application entry point** for **GMX Email Downloader v1.0**. It initializes the `PyQt5` application (`QApplication`), configures logging via `setup_logger()`, instantiates and displays the `GMXMailDownloader` window, starts the Qt event loop, and wraps startup/runtime execution in top-level exception handling and cleanup.

#### 1. Imports & Module Responsibilities

* **Standard Library:** `sys` (for command-line arguments and process exit status) and `logging` (for startup and fatal error reporting).
* **PyQt5:** `QApplication` to manage the GUI application instance, styles, and event loop.
* **Project Modules:** `GMXMailDownloader` from `gui` (the main window/widget) and `setup_logger` from `logger` (file + console logging setup).

#### 2. Startup & Event Loop Sequence (`main()`)

* **Create `QApplication`:** Instantiates `QApplication(sys.argv)` first so Qt GUI widgets and styling can be initialized properly.
* **Configure Logging:** Calls `setup_logger()` and emits an initial `"Starting GMX Email Downloader..."` info log.
* **Instantiate & Show GUI:** Creates `main_window = GMXMailDownloader()` and calls `main_window.show()` to make the window visible.
* **Run Event Loop:** Starts `app.exec_()` and passes its return code to `sys.exit(...)` when the window/application closes.

#### 3. Error Handling, Cleanup & Script Guard

* **Exception Guard:** Catches unexpected exceptions during startup or runtime, logs them with `logging.error(...)`, and avoids an unhandled traceback.
* **Cleanup (`finally`):** Sets `app = None` upon exit.
* **Entry-Point Guard (`if __name__ == "__main__":`):** Ensures `main()` runs only when `main.py` is executed directly as a script rather than imported by another module.

#### 4. Architectural & Implementation Notes

* **Ordering of `setup_logger()` and `GMXMailDownloader()`:** Because `setup_logger()` runs before `GMXMailDownloader()`, the file and console handlers are already attached when `GMXMailDownloader.__init__()` logs its initialization message and attaches `QTextEditHandler`.
* **`sys.exit(app.exec_())` inside a `try...finally` block:** In Python, `sys.exit(...)` raises `SystemExit` (which inherits from `BaseException`, not `Exception`), so normal exits bypass `except Exception` and still execute the `finally` block cleanly.
* **Optional hardening:** For early startup failures *before* `setup_logger()` succeeds (for instance, if a log path isn't writable), or if you want unhandled exceptions anywhere in the event loop logged consistently, you could also log before `setup_logger()` or wrap `setup_logger()` defensively—though for standard execution the current flow is clear and concise.

### 6.6. `utilities.py`

````python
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

````

`utilities.py` provides **shared helper functions** for **GMX Email Downloader v1.0** covering dependency checking/installation, file-path sanitization, and PyInstaller-compatible resource path resolution. It supports runtime portability and file handling across the rest of the application.

#### 1. Package Management (`install_package`, `required_packages`, `check_and_install_packages`)

* **`install_package(package)`:** Runs `[sys.executable, "-m", "pip", "install", package]` via `subprocess.check_call(...)` to install a missing dependency into the active Python environment, logging success or `subprocess.SubprocessError` failures.
* **`required_packages`:** Defines the list of third-party packages (`PyQt5`, `pdfkit`, `pypdf2`, `unidecode`, `lxml`, `reportlab`, `bs4`, `matplotlib`), mirroring the list in the configuration module.
* **`check_and_install_packages()`:** Iterates through `required_packages`, tests availability with `__import__(package)`, and calls `install_package(package)` whenever an `ImportError` is raised.

#### 2. File Path Sanitization (`sanitize_filepath`)

* Replaces characters such as `<`, `>`, `:`, `"`, `/`, `\`, `|`, `?`, `*`, `!`, `<-`, and `->` with underscores (`'_'`) and trims leading/trailing whitespace with `.strip()`.
* Helps clean strings (such as email subjects or attachment/folder names) before using them in local file paths, while logging before and after sanitization.

#### 3. PyInstaller-Compatible Resource Paths (`resource_path`)

* Checks `sys._MEIPASS` (the temporary extraction directory created by PyInstaller `--onefile` bundles) and falls back to `os.path.abspath(".")` during normal script execution.
* Joins `base_path` with `relative_path` (for example, `'icon.ico'` in `gui.py`) so bundled resources resolve reliably regardless of the current working directory.

#### 4. Architectural & Implementation Notes

* **Full-path vs. filename caution in `sanitize_filepath`:** Because `sanitize_filepath` replaces both `'/'` and `'\\'` with `'_'`, passing an *entire* path (like `C:\Users\name\folder`) would flatten directory separators into underscores. It works best on individual filenames or folder names rather than full directory paths.
* **Module import name vs. pip package name:** `check_and_install_packages()` passes each entry in `required_packages` directly to `__import__(package)`. That works when the import name matches the distribution name (such as `lxml`, `reportlab`, `bs4`, `matplotlib`), but for packages whose import name differs from their `pip` name (such as `PyPDF2` vs. `pypdf2` or `beautifulsoup4` vs. `bs4`), an import check may fail or install an unexpected name.
* **Automatic `pip` installation at runtime:** Triggering `pip install` automatically inside a GUI app can be slow, fail in restricted/offline/bundled environments, or surprise users—so it is often safer to run dependency checks during setup or surface clear instructions if a required package is missing.

### 6.7. `GMX_Downloader_v1_0.py`

````python
import subprocess
import sys

# Function to install missing packages
def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# List of required packages
required_packages = ["PyQt5", "pdfkit", "pypdf2", "unidecode", "lxml", "reportlab", "bs4", "matplotlib"]

# Check for required packages and install if missing
for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        install_package(package)

import imaplib
import email
import os
import logging
from email.parser import BytesParser
from lxml import etree
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QListWidget,
QFileDialog, QMessageBox, QInputDialog, QLineEdit, QProgressBar, QDialog, QFormLayout, QScrollArea,
QDialogButtonBox, QTextEdit, QHBoxLayout, QStyleFactory, QListWidgetItem, QTreeWidget, QTreeWidgetItem,
QMenuBar, QMenu, QAction, QMessageBox)
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QIcon, QPalette, QColor, QDesktopServices
import time

# Set up logging with UTF-8 encoding
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[
    logging.FileHandler('gmx_mail_downloader.log', encoding='utf-8'),
    logging.StreamHandler()
])

def sanitize_filepath(filepath):
    # Replace invalid characters in filenames and trim whitespace
    invalid_chars = ['<', '>', ':', '"', '/', '\\', '|', '?', '*', '!', '<-', '->']
    for char in invalid_chars:
        filepath = filepath.replace(char, '_')
    filepath = filepath.strip()
    return filepath

def resource_path(relative_path):
    """Generates an absolute path to the
    provided relative path of a resource

    :Args:
        relative_path (str): the file's name

    :Returns:
        str: absolute path to the file name provided
        as a "relative_path" variable
    """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

# Example implementation of the `eml_to_xml` and `xml_to_pdf` functions with additional logging
def eml_to_xml(eml_path, xml_path):
    from bs4 import BeautifulSoup

    with open(eml_path, "rb") as eml_file:
        msg = BytesParser().parse(eml_file)

    root = etree.Element("email")
    
    # Add headers to XML
    headers = etree.SubElement(root, "headers")
    for header, value in msg.items():
        try:
            header_element = etree.SubElement(headers, header)
            header_element.text = str(value)
        except Exception as e:
            logging.error(f"Error processing header {header}: {e}")
            continue
    
    # Add body to XML
    body = etree.SubElement(root, "body")
    body_text = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" or part.get_content_type() == "text/html":
                try:
                    text = part.get_payload(decode=True).decode("utf-8")
                except UnicodeDecodeError:
                    text = part.get_payload(decode=True).decode("latin1")
                if part.get_content_type() == "text/html":
                    soup = BeautifulSoup(text, "html.parser")
                    text = soup.get_text()
                body_text += text + "\n"
    else:
        if msg.get_content_type() == "text/plain" or msg.get_content_type() == "text/html":
            try:
                text = msg.get_payload(decode=True).decode("utf-8")
            except UnicodeDecodeError:
                text = msg.get_payload(decode=True).decode("latin1")
            if msg.get_content_type() == "text/html":
                soup = BeautifulSoup(text, "html.parser")
                text = soup.get_text()
            body_text += text + "\n"
    
    body.text = body_text.strip()

    # Write XML to file
    tree = etree.ElementTree(root)
    tree.write(xml_path, pretty_print=True, xml_declaration=True, encoding="UTF-8")
    logging.info(f"Successfully created XML file: {xml_path}")


def xml_to_pdf(xml_path, pdf_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import inch
    from lxml import etree

    # Create a PDF document
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    try:
        # Parse XML content
        tree = etree.parse(xml_path)
        root = tree.getroot()

        # Extract headers
        headers = root.find('headers')
        header_text = ""
        for header in headers:
            header_text += f"{header.tag}: {header.text}\n"

        # Extract body
        body = root.find('body')
        body_text = body.text if body is not None else ""

        # Combine header and body text
        text = f"{header_text}\n{body_text}"

        # Wrap text to fit within page width
        lines = text.split("\n")
        wrapped_lines = []
        max_width = width - 2 * inch  # 1-inch margins on each side
        for line in lines:
            while len(line) > 0:
                split_index = len(line)
                while c.stringWidth(line[:split_index], "Helvetica", 12) > max_width and split_index > 0:
                    split_index -= 1
                if split_index == 0:
                    wrapped_lines.append(line)
                    break
                wrapped_lines.append(line[:split_index])
                line = line[split_index:]

        # Write wrapped text to PDF, adding new pages as needed
        y = height - inch  # 1-inch margin from the top
        for wrapped_line in wrapped_lines:
            if y < inch:
                c.showPage()
                y = height - inch
            c.drawString(inch, y, wrapped_line)
            y -= 14  # Move to next line

        c.save()
        logging.info(f"Successfully created PDF file: {pdf_path}")
    except Exception as e:
        logging.error(f"Error generating PDF from XML: {e}")


# Custom input dialog class
class CustomInputDialog(QDialog):
    def __init__(self, icon_path, title, label, is_password=False, parent=None):
        super().__init__(parent)
        self.setWindowIcon(QIcon(icon_path))
        self.setWindowTitle(title)

        layout = QFormLayout(self)
        self.input_field = QLineEdit(self)
        if is_password:
            self.input_field.setEchoMode(QLineEdit.Password)
        
        layout.addRow(label, self.input_field)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def get_input(self):
        return self.input_field.text(), self.exec_() == QDialog.Accepted

# Custom logging handler to update QTextEdit
class QTextEditHandler(logging.Handler):
    def __init__(self, text_edit):
        super().__init__()
        self.text_edit = text_edit

    def emit(self, record):
        msg = self.format(record)
        self.text_edit.append(msg)

class GMXMailDownloader(QWidget):
    def __init__(self):
        super().__init__()
        logging.info("Initializing the GMXMailDownloader GUI...")

        # Initialize log display first
        self.log_display = QTextEdit(self)
        self.log_display.setReadOnly(True)

        self.initUI()

        # Ensure the icon is set correctly
        icon_path = resource_path('icon.png')
        self.setWindowIcon(QIcon(icon_path))

        # Set up logging with QTextEditHandler
        log_handler = QTextEditHandler(self.log_display)
        log_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logging.getLogger().addHandler(log_handler)
        logging.getLogger().setLevel(logging.DEBUG)

    def initUI(self):
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure
        
        class StatsPlotWidget(QWidget):
            def __init__(self, parent=None):
                super().__init__(parent)
                self.figure = Figure(facecolor="white")  # Set white background
                self.canvas = FigureCanvas(self.figure)
                layout = QVBoxLayout()
                layout.addWidget(self.canvas)
                self.setLayout(layout)
        
                self.tooltip_annotations = []  # To store interactive tooltips
        
            def update_plot(self, folder_data):
                # Clear the figure and reset tooltips
                self.figure.clear()
                self.tooltip_annotations = []
        
                # Sort folder data by email count in descending order
                sorted_folders = sorted(folder_data.items(), key=lambda x: x[1], reverse=True)
        
                # Extract folder numbers, names, and email counts
                folder_numbers = list(range(1, len(sorted_folders) + 1))  # 1, 2, 3, ...
                folder_names = [name for name, _ in sorted_folders]
                email_counts = [count for _, count in sorted_folders]
        
                # Create a horizontal bar plot
                ax = self.figure.add_subplot(111)
                y_positions = range(len(folder_numbers))
                bars = ax.barh(y_positions, email_counts, color="skyblue", edgecolor="black")  # Add black edge to bars
        
                # Display email counts on each bar
                for bar, count in zip(bars, email_counts):
                    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                            str(count), va="center", ha="left", fontsize=10, color="black")
        
                # Configure the vertical axis
                ax.set_yticks(y_positions)
                ax.set_yticklabels(folder_numbers, fontsize=10)  # Use folder numbers on the vertical axis
                ax.set_xlabel("Number of Emails", fontsize=12)
                ax.set_title("Emails Per Folder", fontsize=14)
                ax.invert_yaxis()  # Reverse the order for descending visualization
        
                # Add interactive tooltips
                for bar, (y, name) in zip(bars, zip(y_positions, folder_names)):
                    annotation = ax.annotate(
                        name,
                        xy=(bar.get_width(), y),  # Position the tooltip at the end of the bar
                        xytext=(10, 0),  # Offset to the right of the bar
                        textcoords="offset points",
                        ha="left", va="center", fontsize=10, color="black",
                        bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray", facecolor="white", alpha=0.9)
                    )
                    annotation.set_visible(False)  # Initially hide the tooltips
                    self.tooltip_annotations.append((annotation, y))
        
                # Connect the hover event for tooltips
                self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        
                # Adjust the layout to ensure it looks clean
                self.figure.tight_layout()
        
                # Render the plot
                self.canvas.draw()
        
            def on_hover(self, event):
                """Handles mouse hover events for displaying tooltips."""
                if event.inaxes:
                    # Loop through annotations and check if the mouse is near
                    for annotation, y in self.tooltip_annotations:
                        if abs(event.ydata - y) < 0.3:  # Adjust sensitivity
                            annotation.set_visible(True)
                        else:
                            annotation.set_visible(False)
                    self.canvas.draw_idle()  # Redraw the canvas to update visibility

        # Set azure-blue background color and rounded edges
        QApplication.setStyle(QStyleFactory.create('Fusion'))
        palette = QPalette()
        palette.setColor(QPalette.Window, QColor(0, 122, 204))  # Azure-blue color
        palette.setColor(QPalette.Button, QColor(0, 122, 204))
        palette.setColor(QPalette.ButtonText, Qt.white)
        self.setPalette(palette)
    
        # Set up the main window
        self.setWindowTitle("GMX Mail Downloader")
        self.setGeometry(100, 100, 1000, 600)
    
        # Main layout for the application
        main_layout = QVBoxLayout()
    
        # Top layout for folders, email lists, and logs
        top_layout = QHBoxLayout()
    
        # Left layout for folder tree and buttons
        left_layout = QVBoxLayout()
    
        # Folder Tree
        self.folderTree = QTreeWidget()
        self.folderTree.setHeaderLabel("Folders")
        self.folderTree.itemSelectionChanged.connect(self.folder_selected)
        left_layout.addWidget(self.folderTree)
    
        # Load Folders Button
        self.loadFoldersBtn = QPushButton("Load Folders")
        self.loadFoldersBtn.clicked.connect(self.load_folders)
        left_layout.addWidget(self.loadFoldersBtn)
    
        # Email List Widget
        self.emailList = QListWidget()
        self.emailList.setSelectionMode(QListWidget.SingleSelection)
        self.emailList.itemSelectionChanged.connect(self.email_selected)
        left_layout.addWidget(self.emailList)
    
        # Download Emails Button
        self.downloadBtn = QPushButton("Download Emails")
        self.downloadBtn.clicked.connect(self.download_emails)
        left_layout.addWidget(self.downloadBtn)
    
        # Convert to PDF Button
        self.convertBtn = QPushButton("Convert to PDF via XML")
        self.convertBtn.clicked.connect(self.convert_to_pdf)
        left_layout.addWidget(self.convertBtn)
    
        # Progress Bar
        self.progressBar = QProgressBar()
        left_layout.addWidget(self.progressBar)
    
        # Add left layout to top layout
        top_layout.addLayout(left_layout)
    
        # Center layout for email content viewer
        self.emailContent = QTextEdit()
        self.emailContent.setReadOnly(True)
        self.emailContent.setPlaceholderText("Email content will appear here.")
        top_layout.addWidget(self.emailContent)
    
        # Right layout for logs and stats
        right_layout = QVBoxLayout()
    
        # Log Display
        self.log_display = QTextEdit(self)
        self.log_display.setReadOnly(True)
        self.log_display.setStyleSheet("background-color: white; color: black;")
        right_layout.addWidget(self.log_display)
    
        # Stats layout
        stats_layout = QVBoxLayout()
    
        # Bold-faced general stats
        self.statsText = QLabel()
        self.statsText.setText("<b>Total Emails: 0 | Unread Emails: 0</b>")  # Bold-faced content
        self.statsText.setStyleSheet("background-color: white; color: black;")
        stats_layout.addWidget(self.statsText)
    
        # Bar Plot for Folder Data
        self.statsPlot = StatsPlotWidget()
        stats_layout.addWidget(self.statsPlot)

        # Add the menu bar
        self.menu_bar = QMenuBar(self)

        # "File" Menu
        file_menu = QMenu("File", self)
        self.menu_bar.addMenu(file_menu)

        # Add "Load Folders" action
        load_folders_action = QAction("Load Folders", self)
        load_folders_action.triggered.connect(self.load_folders)
        file_menu.addAction(load_folders_action)

        # Add "Download Mails" action
        download_mails_action = QAction("Download Mails", self)
        download_mails_action.triggered.connect(self.download_emails)
        file_menu.addAction(download_mails_action)

        # Add "XML to PDF" action
        xml_to_pdf_action = QAction("XML to PDF", self)
        xml_to_pdf_action.triggered.connect(self.convert_to_pdf)
        file_menu.addAction(xml_to_pdf_action)

        # Add "Close" action
        close_action = QAction("Close", self)
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)

        # "Manuals" Menu (placeholder for now)
        manuals_menu = QMenu("Manuals", self)
        self.menu_bar.addMenu(manuals_menu)

        # "About" Menu
        about_menu = QMenu("About", self)
        self.menu_bar.addMenu(about_menu)

        # Add "About" action
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about_dialog)
        about_menu.addAction(about_action)
    
        # Add the stats layout to the right layout
        right_layout.addLayout(stats_layout)
    
        # Add right layout to top layout
        top_layout.addLayout(right_layout)
    
        # Add top layout to main layout
        main_layout.addLayout(top_layout)

        # Update the main layout to include the menu bar
        main_layout.setMenuBar(self.menu_bar)
    
        # Set main layout for the application
        self.setLayout(main_layout)
    
        # Prompt for credentials at startup
        self.prompt_for_credentials()

    def show_about_dialog(self):
        """Displays the About dialog with app information."""
        about_text = """
        <b>GMX Email Downloader v 1.0 (March 2025)</b><br>
        Author: Dr. rer. nat. Nenad Balaneskovic<br>
        E-Mail: <a href="mailto:balaneskovic@gmx.net">balaneskovic@gmx.net</a><br>
        Github: <a href="https://github.com/NenadBalaneskovic?tab=overview&from=2025-03-01&to=2025-03-14">https://github.com/NenadBalaneskovic</a>
        """
        QMessageBox.about(self, "About GMX Email Downloader", about_text)


    def prompt_for_credentials(self):
        # Set window icon for the input dialogs
        icon_path = resource_path('icon.png')
    
        # Email input dialog
        email_dialog = CustomInputDialog(icon_path, "Login", "Enter your GMX email:", parent=self)
        if email_dialog.exec_() == QDialog.Accepted:
            self.username = email_dialog.input_field.text().strip()
        else:
            self.username = None
    
        if not self.username:
            QMessageBox.critical(self, "Error", "No email provided. Exiting...")
            sys.exit()
    
        # Password input dialog
        password_dialog = CustomInputDialog(icon_path, "Login", "Enter your GMX password:", is_password=True, parent=self)
        if password_dialog.exec_() == QDialog.Accepted:
            self.password = password_dialog.input_field.text().strip()
        else:
            self.password = None
    
        if not self.password:
            QMessageBox.critical(self, "Error", "No password provided. Exiting...")
            sys.exit()
    
        # Connect to GMX
        self.connect_to_gmx()

    def connect_to_gmx(self):
        try:
            self.imap = imaplib.IMAP4_SSL("imap.gmx.com")
            self.imap.login(self.username, self.password)
            QMessageBox.information(self, "Success", "Connected to GMX successfully!")
            logging.info("Connected to GMX successfully")
    
            # Load stats after connecting
            self.load_stats()
        except imaplib.IMAP4.error as e:
            logging.error(f"Authentication failed: {e}")
            QMessageBox.critical(self, "Error", "Authentication failed. Please check your credentials and try again.")
            sys.exit()

    def load_folders(self):
        try:
            # Get the list of folders from the IMAP server
            status, folders = self.imap.list()
            if status != "OK":
                logging.error("Unable to load folders")
                QMessageBox.critical(self, "Error", "Unable to load folders.")
                return
    
            self.folderTree.clear()  # Clear the tree widget before loading new data
            self.folder_map = {}  # Map displayed names to raw folder names
    
            for folder in folders:
                # Parse the raw folder name
                folder_parts = folder.decode().split(' "/" ')
                if len(folder_parts) != 2:
                    logging.warning(f"Skipping invalid folder: {folder}")
                    continue
    
                raw_folder_name = folder_parts[1].strip('"')  # Get the raw folder name
                folder_hierarchy = raw_folder_name.split("/")  # Split by '/' to determine hierarchy
    
                # Build the hierarchy in the QTreeWidget
                current_parent = self.folderTree.invisibleRootItem()  # Start from the root of the tree
                for folder_name in folder_hierarchy:
                    # Check if the folder already exists at this level
                    found_item = None
                    for i in range(current_parent.childCount()):
                        item = current_parent.child(i)
                        if item.text(0) == folder_name:
                            found_item = item
                            break
    
                    if found_item:
                        current_parent = found_item  # Navigate to the existing subfolder
                    else:
                        new_item = QTreeWidgetItem([folder_name])
                        current_parent.addChild(new_item)  # Add new subfolder to the parent
                        current_parent = new_item  # Navigate into the new subfolder
    
                # Set email count and folder mapping on the leaf node
                try:
                    status, _ = self.imap.select(f'"{raw_folder_name}"')  # Use quoted raw folder name
                    if status == "OK":
                        status, messages = self.imap.search(None, "ALL")
                        email_count = len(messages[0].split()) if status == "OK" else 0
                        display_name = f"{folder_hierarchy[-1]} ({email_count} emails)"
                        current_parent.setText(0, display_name)
                        self.folder_map[display_name] = raw_folder_name  # Map display name to raw name
                    else:
                        logging.warning(f"Unable to fetch email count for {raw_folder_name}")
                        self.folder_map[folder_hierarchy[-1]] = raw_folder_name
                except Exception as e:
                    logging.error(f"Error fetching email count for folder {raw_folder_name}: {e}")
                    self.folder_map[folder_hierarchy[-1]] = raw_folder_name
    
            # Refresh stats and update the bar plot
            self.load_stats()
    
            logging.info("Folders loaded successfully")
        except Exception as e:
            logging.error(f"Error loading folders: {e}")
            QMessageBox.critical(self, "Error", "An error occurred while loading folders.")

    def folder_selected(self):
        selected_items = self.folderTree.selectedItems()
        if not selected_items:
            return
    
        # Get the currently selected folder item
        selected_item = selected_items[0]
        display_name = selected_item.text(0)
    
        # Mark the selected folder with a black dot
        if hasattr(self, 'current_folder') and self.current_folder:
            # Remove the black dot from the previously selected folder
            self.current_folder.setText(0, self.current_folder.text(0).rstrip(" •"))
    
        selected_item.setText(0, f"{display_name} •")  # Add the black dot
        self.current_folder = selected_item
    
        # Get the raw folder name and display emails
        raw_folder_name = self.folder_map.get(display_name.rstrip(" •"), display_name.rstrip(" •"))
        if raw_folder_name:
            self.display_emails(raw_folder_name)
        else:
            logging.error(f"Raw folder name not found for display name: {display_name}")

    def display_emails(self, folder_name):
        try:
            # Select the folder
            status, _ = self.imap.select(f'"{folder_name}"')
            if status != "OK":
                logging.error(f"Unable to select folder {folder_name}")
                QMessageBox.critical(self, "Error", f"Unable to select folder {folder_name}.")
                return
    
            # Search for all emails in the selected folder
            status, messages = self.imap.search(None, "ALL")
            if status == "OK" and messages[0]:  # Ensure messages are found
                self.emailList.clear()  # Clear any previous entries in the email list
                for msg_num in messages[0].split():
                    # Fetch email headers
                    status, msg_data = self.imap.fetch(msg_num, "(RFC822.HEADER)")
                    if status == "OK":
                        msg = email.message_from_bytes(msg_data[0][1])
                        subject = msg.get("subject", "No Subject")  # Default to "No Subject" if empty
                        email_item = QListWidgetItem(f"{msg_num.decode()} - {subject}")
                        self.emailList.addItem(email_item)
                    else:
                        logging.warning(f"Failed to fetch email {msg_num.decode()}")
                logging.info(f"Emails displayed for folder: {folder_name}")
            else:
                logging.info(f"No emails found in folder: {folder_name}")
                self.emailList.clear()
                QMessageBox.information(self, "Info", f"No emails found in folder: {folder_name}")
        except Exception as e:
            logging.error(f"Error displaying emails for folder {folder_name}: {e}")

    def email_selected(self):
        try:
            selected_item = self.emailList.currentItem()
            if not selected_item:
                self.emailContent.clear()
                return
    
            # Extract the email number from the selected item
            email_number = selected_item.text().split(" - ")[0]
    
            # Fetch the full email content
            status, msg_data = self.imap.fetch(email_number, "(RFC822)")
            if status == "OK":
                msg = email.message_from_bytes(msg_data[0][1])
    
                # Extract email content
                content = ""
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == "text/plain" and part.get("Content-Disposition") is None:
                            content += part.get_payload(decode=True).decode('utf-8', errors='ignore')
                else:
                    content = msg.get_payload(decode=True).decode('utf-8', errors='ignore')
    
                # Display the content in the email content viewer
                self.emailContent.setPlainText(content)
            else:
                logging.error(f"Unable to fetch the content of email {email_number}")
                self.emailContent.setPlainText("Error: Unable to fetch email content.")
        except Exception as e:
            logging.error(f"Error displaying email content: {e}")
            self.emailContent.setPlainText(f"Error: {e}")

    def load_stats(self):
        try:
            total_emails = 0
            unread_emails = 0
            folder_data = {}  # Folder names and email counts for the bar plot
    
            # Retrieve folder statistics
            status, folders = self.imap.list()
            if status == "OK":
                for folder in folders:
                    folder_parts = folder.decode().split(' "/" ')
                    if len(folder_parts) == 2:
                        folder_name = folder_parts[1].strip('"')
                        self.imap.select(f'"{folder_name}"')
    
                        # Total emails in folder
                        status, messages = self.imap.search(None, "ALL")
                        if status == "OK":
                            email_count = len(messages[0].split())
                            total_emails += email_count
                            folder_data[folder_name] = email_count
    
                        # Unread emails in folder
                        status, messages = self.imap.search(None, "UNSEEN")
                        if status == "OK":
                            unread_emails += len(messages[0].split())
    
            # Update general stats text
            self.statsText.setText(f"<b>Total Emails: {total_emails} | Unread Emails: {unread_emails}</b>")
    
            # Update bar plot with tooltips
            self.statsPlot.update_plot(folder_data)
        except Exception as e:
            logging.error(f"Error loading stats: {e}")
            self.statsText.setText("<b>Error: Unable to load stats.</b>")

    def download_emails(self):
        # Ensure a folder is selected in the folder tree
        selected_items = self.folderTree.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "No Selection", "Please select at least one folder.")
            return
    
        # Ask the user to select a folder for saving emails
        save_folder = QFileDialog.getExistingDirectory(self, "Select Save Folder")
        if not save_folder:
            QMessageBox.warning(self, "No Folder Selected", "Please select a folder to save emails.")
            return
    
        email_counter = 1
        total_emails = 0
    
        # Calculate total number of emails for progress bar
        for selected_item in selected_items:
            folder = self.folder_map.get(selected_item.text(0).rstrip(" •"), selected_item.text(0).rstrip(" •"))
            if not folder:
                logging.error(f"Folder mapping not found for: {selected_item.text(0)}")
                continue
    
            self.imap.select(folder)
            status, messages = self.imap.search(None, "ALL")
            if status == "OK":
                total_emails += len(messages[0].split())
                logging.info(f"Total emails in folder '{folder}': {len(messages[0].split())}")
    
        self.progressBar.setMaximum(total_emails)
        current_progress = 0
    
        # Dictionary to hold email titles for JSON export
        email_titles = {}
    
        # Process each selected folder
        for selected_item in selected_items:
            folder = self.folder_map.get(selected_item.text(0).rstrip(" •"), selected_item.text(0).rstrip(" •"))
            if not folder:
                logging.error(f"Folder mapping not found for: {selected_item.text(0)}")
                continue
    
            self.imap.select(folder)
            status, messages = self.imap.search(None, "ALL")
            if status != "OK":
                logging.error(f"Unable to fetch emails from folder {folder}")
                QMessageBox.critical(self, "Error", f"Unable to fetch emails from folder {folder}.")
                continue
    
            # Process each email in the folder
            for msg_num in messages[0].split():
                try:
                    logging.info(f"Processing email {msg_num.decode()}")
                    status, msg_data = self.imap.fetch(msg_num, "(RFC822)")
                    if status != "OK":
                        logging.error(f"Unable to fetch email {msg_num.decode()}")
                        continue
    
                    # Save the email as an .eml file
                    eml_filename = f"Email_{email_counter}.eml"
                    eml_filepath = os.path.join(save_folder, eml_filename)
                    with open(eml_filepath, "wb") as eml_file:
                        eml_file.write(msg_data[0][1])
    
                    # Save the email as an XML file
                    xml_filename = f"Email_{email_counter}.xml"
                    xml_filepath = os.path.join(save_folder, xml_filename)
                    eml_to_xml(eml_filepath, xml_filepath)
    
                    # Add the email subject to the JSON dictionary
                    msg = email.message_from_bytes(msg_data[0][1])
                    subject = msg.get("subject", "No Subject")  # Default to "No Subject" if empty
                    email_titles[f"Email_{email_counter}"] = subject
    
                    # Process attachments
                    email_subfolder = f"Email_{email_counter}_Attachments"
                    email_subfolder_path = os.path.join(save_folder, email_subfolder)
                    os.makedirs(email_subfolder_path, exist_ok=True)
    
                    for part in msg.walk():
                        if part.get_content_disposition() == 'attachment':
                            attachment_filename = part.get_filename()
                            if not attachment_filename:
                                attachment_filename = "unknown_attachment"
                            attachment_filepath = os.path.join(email_subfolder_path, attachment_filename)
                            with open(attachment_filepath, "wb") as attachment_file:
                                attachment_file.write(part.get_payload(decode=True))
                            logging.info(f"Saved attachment: {attachment_filepath}")
    
                    # Update counters and progress
                    email_counter += 1
                    current_progress += 1
                    self.progressBar.setValue(current_progress)
                    logging.info(f"Progress: {current_progress}/{total_emails}")
                except Exception as e:
                    logging.error(f"Error processing email {msg_num.decode()}: {e}")
                    current_progress += 1  # Ensure progress bar continues
                    self.progressBar.setValue(current_progress)
                    time.sleep(1)  # Retry after a short delay
    
        # Save email titles to a JSON file
        json_filepath = os.path.join(save_folder, "email_titles.json")
        try:
            import json
            with open(json_filepath, "w", encoding="utf-8") as json_file:
                json.dump(email_titles, json_file, ensure_ascii=False, indent=4)
            logging.info(f"Email titles saved as JSON: {json_filepath}")
        except Exception as e:
            logging.error(f"Error saving email titles as JSON: {e}")
    
        QMessageBox.information(self, "Success", "Emails and their attachments have been downloaded, and email titles saved as JSON.")
        logging.info("All emails and their attachments have been downloaded and saved.")

    def convert_to_pdf(self):
        save_folder = QFileDialog.getExistingDirectory(self, "Select Folder with .eml Files")
        if not save_folder:
            QMessageBox.warning(self, "No Folder Selected", "Please select a folder with .eml files.")
            return

        eml_files = [f for f in os.listdir(save_folder) if f.endswith('.eml')]
        if not eml_files:
            QMessageBox.warning(self, "No .eml Files Found", "No .eml files were found in the selected folder.")
            return

        self.progressBar.setMaximum(len(eml_files))
        current_progress = 0

        success = True  # Flag to check if all conversions were successful

        for eml_file in eml_files:
            eml_filepath = os.path.join(save_folder, eml_file)
            xml_filepath = os.path.join(save_folder, eml_file.replace('.eml', '.xml'))
            pdf_filepath = os.path.join(save_folder, eml_file.replace('.eml', '.pdf'))

            try:
                logging.info(f"Converting {eml_file} to XML")
                # Convert .eml to .xml
                eml_to_xml(eml_filepath, xml_filepath)
                logging.info(f"Successfully converted {eml_file} to XML")

                logging.info(f"Converting {eml_file} to PDF")
                # Convert .xml to .pdf
                xml_to_pdf(xml_filepath, pdf_filepath)
                logging.info(f"Successfully converted {eml_file} to PDF")

                current_progress += 1
                self.progressBar.setValue(current_progress)
            except Exception as e:
                logging.error(f"Error converting {eml_file} to PDF: {e}")
                success = False

        if success:
            QMessageBox.information(self, "Success", "All emails have been converted to PDFs via XML.")
        else:
            QMessageBox.warning(self, "Error", "Some emails could not be converted to PDFs. Check the log for details.")


if __name__ == "__main__":
    try:
        app = QApplication.instance() or QApplication(sys.argv)
        ex = GMXMailDownloader()
        ex.show()
        sys.exit(app.exec_())
    except Exception as e:
        logging.error(f"An error occurred: {e}")
    finally:
        app = None  # Clean up application

````

`GMX_Downloader_v1_0.py` is a **monolithic, single-file prototype/implementation** of **GMX Email Downloader v1.0** that bundles dependency auto-installation, path/logging helpers, `.eml` → `.xml` → `.pdf` conversion routines, a custom password/input dialog, a `matplotlib`-backed statistics plot widget, and the full `GMXMailDownloader` GUI and IMAP workflow into one script (truncated in the provided snippet mid-way through `download_emails`).

Compared to the modular files examined earlier (`config`, `logger`, `utilities`, `functions`, `gui`, `main`), this script represents an **all-in-one version** where helper functions, UI widgets, and IMAP/file logic live side by side in a single file.

#### 1. Bootstrap Dependency Check & Core Imports

* Runs an upfront `for package in required_packages` loop before importing third-party libraries, calling `subprocess.check_call([sys.executable, "-m", "pip", "install", package])` on `ImportError`.
* Imports `imaplib`, `email`, `BytesParser`, `lxml.etree`, `PyQt5` widgets/core/GUI classes, `os`, `logging`, and `time`.
* Configures `logging.basicConfig` with `DEBUG` level, a UTF-8 `gmx_mail_downloader.log` file handler, and a console `StreamHandler`.

#### 2. Path Utilities & Format Converters

* **`sanitize_filepath` & `resource_path`:** Provide filename character replacement and `sys._MEIPASS` / current-directory resource resolution, matching the helper logic in `utilities.py`.
* **`eml_to_xml` & `xml_to_pdf`:** Convert `.eml` messages into UTF-8 XML (`<headers>` and `<body>`, stripping HTML via `BeautifulSoup`) and render A4 PDFs with 1-inch margins via `reportlab.pdfgen.canvas`—with a guard (`if split_index == 0: wrapped_lines.append(line); break`) to avoid getting stuck on a single unbreakable token wider than `max_width`.

#### 3. Custom Dialogs & Live Log Handler

* **`CustomInputDialog`:** Subclasses `QDialog` using `QFormLayout` and `QDialogButtonBox` (`Ok`/`Cancel`), optionally masking input with `QLineEdit.Password`, and exposes `get_input()`.
* **`QTextEditHandler`:** Appends formatted log records into a `QTextEdit` widget.

#### 4. `GMXMailDownloader` & Embedded `StatsPlotWidget`

* **`StatsPlotWidget` (defined inside `initUI`):** Embeds a `matplotlib` `FigureCanvasQTAgg` horizontal bar chart (`"Emails Per Folder"`), sorts folders by email count descending, labels bars with counts and numbered y-ticks (`1, 2, 3...`), and attaches a `motion_notify_event` hover handler to reveal folder-name annotations dynamically.
* **Three-Column Layout (`initUI`):**
* **Left column:** Folder tree (`folderTree`), `"Load Folders"` button, email list (`emailList`), `"Download Emails"` button, `"Convert to PDF via XML"` button, and `progressBar`.
* **Center column:** Read-only `emailContent` viewer (`QTextEdit`).
* **Right column:** `log_display`, `statsText` (`Total Emails` / `Unread Emails`), and `statsPlot`.


* **Menu Bar & Startup Flow:** Sets up **File**, **Manuals** (placeholder), and **About** menus, then calls `self.prompt_for_credentials()` at the end of `initUI()` to request GMX email and password via `CustomInputDialog` and immediately authenticate via `connect_to_gmx()`.

#### 5. IMAP & Download Operations (Visible Through `download_emails`)

* **`connect_to_gmx`, `load_folders`, `folder_selected`, `display_emails`, `email_selected`, `load_stats`:** Implement IMAP SSL login (`imap.gmx.com`), hierarchical folder tree construction with per-folder email counts, visual selection markers (`" •"`), header/message viewing, and folder/unread statistics.
* **`download_emails` (partial in snippet):** Validates folder selection and save directory, computes `total_emails` for `progressBar`, loops over selected folders/messages (`RFC822`), writes `Email_{n}.eml` and `Email_{n}.xml`, and collects email subjects into `email_titles` before the snippet cuts off.

#### 6. Architectural & Implementation Notes

* **Monolithic vs. Modular Evolution:** This file contains rich UI elements missing from the earlier `gui.py` snippet—specifically the center `emailContent` viewer, `StatsPlotWidget` horizontal bar chart with hover tooltips, `folder_selected` dot indicator, and `prompt_for_credentials()` login flow—while consolidating helpers that were split into `utilities.py`, `logger.py`, and `functions.py` in the modular layout.
* **Startup & UI Coupling:** Calling `prompt_for_credentials()` inside `initUI()` triggers modal dialogs and network login before the main window is shown (`main_window.show()`), and `sys.exit()` is called directly on missing credentials or failed authentication.
* **Snippet Cutoff:** The provided text ends mid-line inside `download_emails` (`email_titles[f"Email_{email`), so attachment extraction, JSON export, and any `if __name__ == "__main__":` block at the bottom of the file are not visible here.

### 6.8. `requirements.txt`

````text
PyQt5==5.15.7
pdfkit==1.0.0
pypdf2==3.0.1
unidecode==1.3.6
lxml==4.9.3
reportlab==3.6.12
beautifulsoup4==4.12.2
matplotlib==3.7.1

````

`requirements.txt` pins the **exact third-party dependency versions** for **GMX Email Downloader v1.0**. Using pinned versions (`==`) makes environment setup reproducible across machines and matches the eight packages listed in the configuration and utility modules.

#### Dependency Breakdown

| Package | Pinned Version | Primary Role in Project 42 |
| --- | --- | --- |
| **`PyQt5`** | `5.15.7` | Desktop GUI framework (`QWidget`, layouts, tree/list/text widgets, dialogs, menus, progress bar, and Qt event loop). |
| **`pdfkit`** | `1.0.0` | Python wrapper for `wkhtmltopdf` to render HTML to PDF (declared in dependencies; requires the external `wkhtmltopdf` binary if used). |
| **`pypdf2`** | `3.0.1` | PDF reading/manipulation library (declared in dependencies for potential PDF inspection, merging, or post-processing workflows). |
| **`unidecode`** | `1.3.6` | Transliterates Unicode text into ASCII equivalents (useful for normalizing filenames, folder names, or text fields). |
| **`lxml`** | `4.9.3` | High-performance XML/HTML parsing and serialization (`lxml.etree`), used to build and parse email XML files. |
| **`reportlab`** | `3.6.12` | Programmatic PDF generation (`canvas.Canvas`, page sizes such as `A4`, text measurement and wrapping), used in `xml_to_pdf`. |
| **`beautifulsoup4`** | `4.12.2` | HTML parser (`bs4.BeautifulSoup`), used to extract plain text from `text/html` email parts during `.eml` → `.xml` conversion. |
| **`matplotlib`** | `3.7.1` | Plotting library (`Figure`, `FigureCanvasQTAgg`), used to render the horizontal bar chart of emails per folder with hover tooltips. |

#### Practical & Architectural Notes

* **Exact alignment with `REQUIRED_PACKAGES`:** Every one of the eight packages in `requirements.txt` corresponds to an entry in `REQUIRED_PACKAGES` (`PyQt5`, `pdfkit`, `pypdf2`, `unidecode`, `lxml`, `reportlab`, `bs4`, `matplotlib`), though note that `beautifulsoup4` is imported as `bs4` and `pypdf2` is typically imported as `PyPDF2` or `pypdf`.
* **External system dependency for `pdfkit`:** Unlike pure-Python packages in the list, `pdfkit` relies on an external `wkhtmltopdf` executable installed on the host operating system if HTML-to-PDF conversion via `pdfkit` is invoked.
* **Reproducibility vs. future upgrades:** Exact `==` pinning ensures consistent behavior for v1.0, while upgrading `PyQt5` or `matplotlib` later should be tested against custom `QPalette` styling and `FigureCanvasQTAgg` hover events.

---

## 7. Security & Privacy Considerations
* **Read-Only Server Guarantee:** Opening folders with `mail.select(folder, readonly=True)` ensures GMX never marks unread messages as read or modifies mailbox state.
* **Local-First Architecture:** All credentials (`.env`), seen-message indexes (`imap_seen.json`), and downloaded archives remain strictly on the user's local machine—no third-party cloud relays or telemetry are used.
* **Credential Hygiene:** Passwords are masked by default in the UI (`show="*"`) and stored locally in `.env`, which should be excluded from version control via `.gitignore`.

---

## 8. Future Roadmap (v1.1+)
* **OS Keyring Integration:** Replace plaintext `.env` password storage with `keyring` (Windows Credential Manager) for encrypted credential storage.
* **Date-Range & Search Filters:** Add IMAP `SINCE` / `BEFORE` date pickers and sender/subject filter inputs directly in the GUI.
* **Multi-Folder Batch Archiving:** Allow users to select multiple folders (e.g., `INBOX` + `Sent` + custom subfolders) via checkboxes for single-click full-account backups.
* **SQLite / CSV Export Option:** Provide an optional structured database or CSV index alongside `.txt` summaries for easier spreadsheet auditing.

---

## 9. References

1. 

* **RFC 3501 / RFC 9051 — Internet Message Access Protocol (IMAP):** Core specifications for folder synchronization, message retrieval, and mailbox state handling (IMAP4rev1 / IMAP4rev2).
* **RFC 1939 — Post Office Protocol – Version 3 (POP3):** Specification for downloading messages from a remote mail server to a local client.
* **RFC 5322 — Internet Message Format:** Standard syntax for email headers (`From`, `To`, `Subject`, `Date`, `Message-ID`) and message bodies.
* **RFC 2045–2047 & RFC 2231 — Multipurpose Internet Mail Extensions (MIME):** Standards governing multipart messages, character encodings, non-ASCII headers, and file attachments.
* **RFC 6530 / RFC 6532 — Email Address Internationalization & Internationalized Email Headers:** Support for UTF-8 in headers and addresses.
* **GMX Help Center — IMAP, POP3 & SMTP Server Configuration:** Official server hostnames (`imap.gmx.net` / `pop.gmx.net` / `mail.gmx.com`), ports (`993` / `995` / `587` / `465`), encryption requirements (`SSL`/`TLS`/`STARTTLS`), and mailbox setting notes.
* **IETF TLS Specifications (RFC 8446 — TLS 1.3 & RFC 5246 — TLS 1.2):** Transport-layer encryption standards used to protect credentials and message traffic in transit.
* **Runtime & Standard Library Documentation:** Official documentation for your chosen language and built-in networking/file I/O modules (e.g., Python `imaplib`, `poplib`, `email`, `ssl`, or equivalent).
* **GUI Framework Documentation:** Official docs for the desktop UI toolkit used in v1.0 (e.g., `tkinter` / `CustomTkinter`, `PyQt` / `PySide`, `wxPython`, or `Electron`).
* **Local Storage & Packaging Tools:** Documentation for your output formats (e.g., `.eml`, `.mbox`, JSON metadata, SQLite index) and build/packaging utilities (e.g., PyInstaller), plus any project-specific PDFs or notes from your workspace.

2. [![Jupyter Notebook | English](https://img.shields.io/badge/Jupyter%20Notebook-English-yellowblue?logoColor=blue&labelColor=yellow)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/30195cf87e4cc457526ad9c402f6b2af2a37bd1e/SemanticQuantumDrift/AI_Agent_Orchestration_GUI.ipynb)

3. [![AI_Agent_Orchestration_GUI_v1_0_Report | English](https://img.shields.io/badge/AI_Agent_Orchestration_GUI_v1_0_%20Report-English-yellowblue?logoColor=blue&labelColor=red)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/b144564ef0e73649c014744dbf84804a7b12c19f/SemanticQuantumDrift/Project41_AI_Agent_Orchestration_GUI_Report.pdf)

---