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




