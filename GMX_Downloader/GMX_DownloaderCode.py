import subprocess
import sys
import imaplib
import email
import os
import logging
from email.parser import BytesParser
from lxml import etree
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel,
                             QPushButton, QListWidget, QFileDialog,
                             QMessageBox,
                             QInputDialog, QLineEdit, QProgressBar, QDialog,
                             QFormLayout, QScrollArea, QDialogButtonBox,
                             QTextEdit,
                             QHBoxLayout, QStyleFactory, QListWidgetItem,
                             QTreeWidget,
                             QTreeWidgetItem, QMenuBar, QMenu, QAction)
from PyQt5.QtCore import Qt  # , QUrl
from PyQt5.QtGui import QIcon, QPalette, QColor  # , QDesktopServices
import time
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

# Function to install missing packages


def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# List of required packages


required_packages = ["PyQt5", "pdfkit", "pypdf2", "unidecode", "lxml",
                     "reportlab", "bs4", "matplotlib"]

# Check for required packages and install if missing
for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        install_package(package)

# Set up logging with UTF-8 encoding
logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('gmx_mail_downloader.log',
                                                  encoding='utf-8'),
                              logging.StreamHandler()])


def sanitize_filepath(filepath):
    # Replace invalid characters in filenames and trim whitespace
    invalid_chars = ['<', '>', ':', '"', '/',
                     '\\', '|', '?', '*', '!', '<-', '->']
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

# Example implementation of the `eml_to_xml` and `xml_to_pdf` functions with
# additional logging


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
    tree.write(xml_path, pretty_print=True, xml_declaration=True,
               encoding="UTF-8")
    logging.info(f"Successfully created XML file: {xml_path}")


def xml_to_pdf(xml_path, pdf_path):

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
    def __init__(self, icon_path, title, label,
                 is_password=False, parent=None):
        super().__init__(parent)
        self.setWindowIcon(QIcon(icon_path))
        self.setWindowTitle(title)

        layout = QFormLayout(self)
        self.input_field = QLineEdit(self)
        if is_password:
            self.input_field.setEchoMode(QLineEdit.Password)

        layout.addRow(label, self.input_field)

        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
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
        log_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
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
                sorted_folders = sorted(folder_data.items(),
                                        key=lambda x: x[1], reverse=True)

                # Extract folder numbers, names, and email counts
                # 1, 2, 3, ...
                folder_numbers = list(range(1,
                                            len(sorted_folders) + 1))
                folder_names = [name for name, _ in sorted_folders]
                email_counts = [count for _, count in sorted_folders]

                # Create a horizontal bar plot
                ax = self.figure.add_subplot(111)
                y_positions = range(len(folder_numbers))
                bars = ax.barh(y_positions, email_counts, color="skyblue",
                               edgecolor="black")  # Add black edge to bars

                # Display email counts on each bar
                for bar, count in zip(bars, email_counts):
                    ax.text(bar.get_width() + 5, bar.get_y() +
                            bar.get_height() / 2,
                            str(count), va="center", ha="left",
                            fontsize=10, color="black")

                # Configure the vertical axis
                ax.set_yticks(y_positions)
                # Use folder numbers on the vertical axis
                ax.set_yticklabels(folder_numbers, fontsize=10)
                ax.set_xlabel("Number of Emails", fontsize=12)
                ax.set_title("Emails Per Folder", fontsize=14)
                # Reverse the order for descending visualization
                ax.invert_yaxis()

                # Add interactive tooltips
                for bar, (y, name) in zip(bars, zip(y_positions,
                                                    folder_names)):
                    annotation = ax.annotate(
                        name,
                        # Position the tooltip at the end of the bar
                        xy=(bar.get_width(), y),
                        xytext=(10, 0),  # Offset to the right of the bar
                        textcoords="offset points",
                        ha="left", va="center", fontsize=10, color="black",
                        bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray",
                                  facecolor="white", alpha=0.9)
                    )
                    # Initially hide the tooltips
                    annotation.set_visible(False)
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
                    # Redraw the canvas to update visibility
                    self.canvas.draw_idle()

        # Set azure-blue background color and rounded edges
        QApplication.setStyle(QStyleFactory.create('Fusion'))
        palette = QPalette()
        # Azure-blue color
        palette.setColor(QPalette.Window, QColor(0, 122, 204))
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
        self.log_display.setStyleSheet(
            "background-color: white; color: black;")
        right_layout.addWidget(self.log_display)

        # Stats layout
        stats_layout = QVBoxLayout()

        # Bold-faced general stats
        self.statsText = QLabel()
        # Bold-faced content
        self.statsText.setText("<b>Total Emails: 0 | Unread Emails: 0</b>")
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
        E-Mail: <a href=
        "mailto:balaneskovic@gmx.net">balaneskovic@gmx.net</a><br>
        Github: <a href=
        "https://github.com/NenadBalaneskovic?tab=overview&from=2025-03-01&to=2025-03-14">https://github.com/NenadBalaneskovic</a>
        """
        QMessageBox.about(self, "About GMX Email Downloader", about_text)

    def prompt_for_credentials(self):
        # Set window icon for the input dialogs
        icon_path = resource_path('icon.png')

        # Email input dialog
        email_dialog = CustomInputDialog(icon_path, "Login",
                                         "Enter your GMX email:", parent=self)
        if email_dialog.exec_() == QDialog.Accepted:
            self.username = email_dialog.input_field.text().strip()
        else:
            self.username = None

        if not self.username:
            QMessageBox.critical(self, "Error",
                                 "No email provided. Exiting...")
            sys.exit()

        # Password input dialog
        password_dialog = CustomInputDialog(icon_path, "Login",
                                            "Enter your GMX password:",
                                            is_password=True, parent=self)
        if password_dialog.exec_() == QDialog.Accepted:
            self.password = password_dialog.input_field.text().strip()
        else:
            self.password = None

        if not self.password:
            QMessageBox.critical(self, "Error",
                                 "No password provided. Exiting...")
            sys.exit()

        # Connect to GMX
        self.connect_to_gmx()

    def connect_to_gmx(self):
        try:
            self.imap = imaplib.IMAP4_SSL("imap.gmx.com")
            self.imap.login(self.username, self.password)
            QMessageBox.information(self, "Success",
                                    "Connected to GMX successfully!")
            logging.info("Connected to GMX successfully")

            # Load stats after connecting
            self.load_stats()
        except imaplib.IMAP4.error as e:
            logging.error(f"Authentication failed: {e}")
            QMessageBox.critical(self, "Error",
                                 "Authentication failed. " +
                                 "Please check your credentials and try again."
                                 )
            sys.exit()

    def load_folders(self):
        try:
            # Get the list of folders from the IMAP server
            status, folders = self.imap.list()
            if status != "OK":
                logging.error("Unable to load folders")
                QMessageBox.critical(self, "Error", "Unable to load folders.")
                return

            # Clear the tree widget before loading new data
            self.folderTree.clear()
            # Map displayed names to raw folder names
            self.folder_map = {}

            for folder in folders:
                # Parse the raw folder name
                folder_parts = folder.decode().split(' "/" ')
                if len(folder_parts) != 2:
                    logging.warning(f"Skipping invalid folder: {folder}")
                    continue

                # Get the raw folder name
                raw_folder_name = folder_parts[1].strip('"')
                # Split by '/' to determine hierarchy
                folder_hierarchy = raw_folder_name.split("/")

                # Build the hierarchy in the QTreeWidget
                # Start from the root of the tree
                current_parent = self.folderTree.invisibleRootItem()
                for folder_name in folder_hierarchy:
                    # Check if the folder already exists at this level
                    found_item = None
                    for i in range(current_parent.childCount()):
                        item = current_parent.child(i)
                        if item.text(0) == folder_name:
                            found_item = item
                            break

                    if found_item:
                        # Navigate to the existing subfolder
                        current_parent = found_item
                    else:
                        new_item = QTreeWidgetItem([folder_name])
                        # Add new subfolder to the parent
                        current_parent.addChild(new_item)
                        # Navigate into the new subfolder
                        current_parent = new_item

                # Set email count and folder mapping on the leaf node
                try:
                    # Use quoted raw folder name
                    status, _ = self.imap.select(f'"{raw_folder_name}"')
                    if status == "OK":
                        status, messages = self.imap.search(None, "ALL")
                        email_count = len(messages[0].split()) if status == "OK" else 0
                        display_name = f"{folder_hierarchy[-1]} ({email_count} emails)"
                        current_parent.setText(0, display_name)
                        # Map display name to raw name
                        self.folder_map[display_name] = raw_folder_name
                    else:
                        logging.warning(
                            f"Unable to fetch email count for {raw_folder_name}")
                        self.folder_map[folder_hierarchy[-1]] = raw_folder_name
                except Exception as e:
                    logging.error(
                        f"Error fetching email count for folder {raw_folder_name}: {e}")
                    self.folder_map[folder_hierarchy[-1]] = raw_folder_name

            # Refresh stats and update the bar plot
            self.load_stats()

            logging.info("Folders loaded successfully")
        except Exception as e:
            logging.error(f"Error loading folders: {e}")
            QMessageBox.critical(self, "Error",
                                 "An error occurred while loading folders.")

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
            self.current_folder.setText(0,
                                        self.current_folder.text(0).rstrip(" •"))

        selected_item.setText(0, f"{display_name} •")  # Add the black dot
        self.current_folder = selected_item

        # Get the raw folder name and display emails
        raw_folder_name = self.folder_map.get(display_name.rstrip(" •"),
                                              display_name.rstrip(" •"))
        if raw_folder_name:
            self.display_emails(raw_folder_name)
        else:
            logging.error(
                f"Raw folder name not found for display name: {display_name}")

    def display_emails(self, folder_name):
        try:
            # Select the folder
            status, _ = self.imap.select(f'"{folder_name}"')
            if status != "OK":
                logging.error(f"Unable to select folder {folder_name}")
                QMessageBox.critical(self, "Error",
                                     f"Unable to select folder {folder_name}.")
                return

            # Search for all emails in the selected folder
            status, messages = self.imap.search(None, "ALL")
            if status == "OK" and messages[0]:  # Ensure messages are found
                # Clear any previous entries in the email list
                self.emailList.clear()
                for msg_num in messages[0].split():
                    # Fetch email headers
                    status, msg_data = self.imap.fetch(msg_num,
                                                       "(RFC822.HEADER)")
                    if status == "OK":
                        msg = email.message_from_bytes(msg_data[0][1])
                        # Default to "No Subject" if empty
                        subject = msg.get("subject", "No Subject")
                        email_item = QListWidgetItem(f"{msg_num.decode()} - {subject}")
                        self.emailList.addItem(email_item)
                    else:
                        logging.warning(
                            f"Failed to fetch email {msg_num.decode()}")
                logging.info(f"Emails displayed for folder: {folder_name}")
            else:
                logging.info(f"No emails found in folder: {folder_name}")
                self.emailList.clear()
                QMessageBox.information(self, "Info",
                                        f"No emails found in folder: {folder_name}")
        except Exception as e:
            logging.error(
                f"Error displaying emails for folder {folder_name}: {e}")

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
                            content += part.get_payload(decode=True).decode(
                                'utf-8', errors='ignore')
                else:
                    content = msg.get_payload(decode=True).decode('utf-8',
                                                                  errors='ignore')

                # Display the content in the email content viewer
                self.emailContent.setPlainText(content)
            else:
                logging.error(f"Unable to fetch the content of email {email_number}")
                self.emailContent.setPlainText("Error: Unable" +
                                               " to fetch email content.")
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
            self.statsText.setText(
                f"<b>Total Emails: {total_emails} | Unread Emails: {unread_emails}</b>")

            # Update bar plot with tooltips
            self.statsPlot.update_plot(folder_data)
        except Exception as e:
            logging.error(f"Error loading stats: {e}")
            self.statsText.setText("<b>Error: Unable to load stats.</b>")

    def download_emails(self):
        # Ensure a folder is selected in the folder tree
        selected_items = self.folderTree.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "No Selection",
                                "Please select at least one folder.")
            return

        # Ask the user to select a folder for saving emails
        save_folder = QFileDialog.getExistingDirectory(self,
                                                       "Select Save Folder")
        if not save_folder:
            QMessageBox.warning(self, "No Folder Selected",
                                "Please select a folder to save emails.")
            return

        email_counter = 1
        total_emails = 0

        # Calculate total number of emails for progress bar
        for selected_item in selected_items:
            folder = self.folder_map.get(selected_item.text(0).rstrip(" •"),
                                         selected_item.text(0).rstrip(" •"))
            if not folder:
                logging.error(
                    f"Folder mapping not found for: {selected_item.text(0)}")
                continue

            self.imap.select(folder)
            status, messages = self.imap.search(None, "ALL")
            if status == "OK":
                total_emails += len(messages[0].split())
                logging.info(
                    f"Total emails in folder '{folder}': {len(messages[0].split())}")

        self.progressBar.setMaximum(total_emails)
        current_progress = 0

        # Dictionary to hold email titles for JSON export
        email_titles = {}

        # Process each selected folder
        for selected_item in selected_items:
            folder = self.folder_map.get(selected_item.text(0).rstrip(" •"),
                                         selected_item.text(0).rstrip(" •"))
            if not folder:
                logging.error(
                    f"Folder mapping not found for: {selected_item.text(0)}")
                continue

            self.imap.select(folder)
            status, messages = self.imap.search(None, "ALL")
            if status != "OK":
                logging.error(f"Unable to fetch emails from folder {folder}")
                QMessageBox.critical(self, "Error",
                                     f"Unable to fetch emails from folder {folder}.")
                continue

            # Process each email in the folder
            for msg_num in messages[0].split():
                try:
                    logging.info(f"Processing email {msg_num.decode()}")
                    status, msg_data = self.imap.fetch(msg_num, "(RFC822)")
                    if status != "OK":
                        logging.error(
                            f"Unable to fetch email {msg_num.decode()}")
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
                    # Default to "No Subject" if empty
                    subject = msg.get("subject", "No Subject")
                    email_titles[f"Email_{email_counter}"] = subject

                    # Process attachments
                    email_subfolder = f"Email_{email_counter}_Attachments"
                    email_subfolder_path = os.path.join(save_folder,
                                                        email_subfolder)
                    os.makedirs(email_subfolder_path, exist_ok=True)

                    for part in msg.walk():
                        if part.get_content_disposition() == 'attachment':
                            attachment_filename = part.get_filename()
                            if not attachment_filename:
                                attachment_filename = "unknown_attachment"
                            attachment_filepath = os.path.join(email_subfolder_path,
                                                               attachment_filename)
                            with open(attachment_filepath, "wb") as attachment_file:
                                attachment_file.write(
                                    part.get_payload(decode=True))
                            logging.info(
                                f"Saved attachment: {attachment_filepath}")

                    # Update counters and progress
                    email_counter += 1
                    current_progress += 1
                    self.progressBar.setValue(current_progress)
                    logging.info(
                        f"Progress: {current_progress}/{total_emails}")
                except Exception as e:
                    logging.error(
                        f"Error processing email {msg_num.decode()}: {e}")
                    current_progress += 1  # Ensure progress bar continues
                    self.progressBar.setValue(current_progress)
                    time.sleep(1)  # Retry after a short delay

        # Save email titles to a JSON file
        json_filepath = os.path.join(save_folder, "email_titles.json")
        try:
            import json
            with open(json_filepath, "w", encoding="utf-8") as json_file:
                json.dump(email_titles, json_file,
                          ensure_ascii=False, indent=4)
            logging.info(f"Email titles saved as JSON: {json_filepath}")
        except Exception as e:
            logging.error(f"Error saving email titles as JSON: {e}")

        QMessageBox.information(self, "Success",
                                "Emails and their attachments have been" +
                                " downloaded, and email titles saved as JSON.")
        logging.info("All emails and their attachments have been" +
                     " downloaded and saved.")

    def convert_to_pdf(self):
        save_folder = QFileDialog.getExistingDirectory(self,
                                                       "Select Folder with" +
                                                       " .eml Files")
        if not save_folder:
            QMessageBox.warning(self, "No Folder Selected",
                                "Please select a folder with .eml files.")
            return

        eml_files = [f for f in os.listdir(save_folder) if f.endswith('.eml')]
        if not eml_files:
            QMessageBox.warning(self, "No .eml Files Found",
                                "No .eml files were found in"
                                + " the selected folder.")
            return

        self.progressBar.setMaximum(len(eml_files))
        current_progress = 0

        success = True  # Flag to check if all conversions were successful

        for eml_file in eml_files:
            eml_filepath = os.path.join(save_folder, eml_file)
            xml_filepath = os.path.join(
                save_folder, eml_file.replace('.eml', '.xml'))
            pdf_filepath = os.path.join(
                save_folder, eml_file.replace('.eml', '.pdf'))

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
            QMessageBox.information(self, "Success",
                                    "All emails have been converted to" +
                                    "PDFs via XML.")
        else:
            QMessageBox.warning(self, "Error",
                                "Some emails could not be converted to PDFs." +
                                " Check the log for details.")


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
