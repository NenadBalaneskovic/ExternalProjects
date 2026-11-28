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

        # Initialize attributes
        self.folder_map = {}  # To map display names to raw IMAP folder names
        self.imap = None  # To hold the IMAP connection object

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
        """Sets up the user interface components."""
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
        self.loadFoldersBtn.clicked.connect(lambda: load_folders(self.imap, self.folderTree, self.folder_map))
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
        """Sets up the menu bar with File, Manuals, and About menus."""
        # File menu
        file_menu = QMenu("File", self)
        load_folders_action = QAction("Load Folders", self)
        load_folders_action.triggered.connect(lambda: load_folders(self.imap, self.folderTree, self.folder_map))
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
