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
