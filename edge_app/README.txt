WHEAT RUST ASSISTANT - EDGE VERSION (runs on a normal laptop CPU)
=================================================================

What it does
------------
* Checks a wheat photo for rust, measures how much of the leaf is infected (severity) and where, and marks the rust in red.
* Checks whether the photo looks like septoria leaf blotch instead of rust.
* Warns when the result may not be reliable.
* Writes a full report with advice from 8 trusted documents (with sources), downloadable as PDF and Word.
* Answers questions about the photo and about wheat rust in a chat.

The photo analysis runs fully offline on the CPU, with three ONNX models (about 75 MB in total, no GPU and no PyTorch needed).
The description, the report and the chat use Google Gemini, so they need the internet and a free Gemini API key.

Requirements
------------
* Windows 10/11, macOS or Linux, at least 4 GB of RAM (8 GB recommended), about 1.5 GB of free disk space for the Python packages.
* Python 3.10, 3.11 or 3.12 (check with:  python --version ).
  If Python is missing, install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH" during the installation.

Install (once)
--------------
1. Unzip this folder, for example to  C:\wheat_rust_edge_app
2. Open a Command Prompt in that folder: in File Explorer, open the folder, click the address bar, type  cmd  and press Enter.
3. Run:
       python -m pip install -r requirements.txt
   (this takes a few minutes the first time)

Gemini API key (once, needed for description, report and chat)
---------------------------------------------------------------
1. Get a free key at https://aistudio.google.com  ->  "Get API key"  ->  "Create API key".
2. Create a text file named  gemini_api_key.txt  in this folder and paste the key into it (only the key, one line).
   Never share this file or upload it to GitHub.

Start the app
-------------
* Windows: double-click  start_app.bat
* Or in the Command Prompt:  python app.py
The app opens in your web browser (address http://127.0.0.1:7860). Keep the black window open while you use the app; close it to stop.

Use the app
-----------
1. Tab "Analyse a photo": upload a wheat photo (or click an example photo), tick the services you want and press "Analyse".
   "Settings" lets you stop the photo from being sent to Gemini (then only the measurements are sent, as text).
2. Tab "Ask the assistant": ask about your photo or about wheat rust in general. Off-topic questions are politely declined.
3. Tab "About": the models, how well they work, and their limits.

Notes
-----
* The free Gemini tier has limits (for example 15 requests per minute and a few hundred per day for Gemini Flash-Lite). If the limit is
  reached, the app says so; the photo analysis keeps working.
* models/config.json holds the settings (threshold, warning cut-offs, Gemini requests per minute).
* This assistant supports, but does not replace, an agricultural expert.
