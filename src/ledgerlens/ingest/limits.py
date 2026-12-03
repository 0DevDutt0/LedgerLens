"""Ingestion limits (phase 02 Global Constraints; design D4).

Every value here is a contract. Changing one requires a design change and a new receipt.
"""

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PAGES = 8
MAX_PIXELS_PER_PAGE = 25_000_000
MAX_RENDER_WIDTH = 3000
MAX_RENDER_HEIGHT = 4000
DOCUMENT_TIMEOUT_S = 60.0
MAX_WORKER_STDOUT_BYTES = 4 * 1024 * 1024
DPI = 150
