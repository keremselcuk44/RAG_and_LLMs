import sys
import logging
from colorama import init as colorama_init

# Windows terminalindeki Unicode / renk sorunlarını çözer
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

colorama_init(autoreset=True)

def setup_logging(log_file: str = "pipeline.log") -> logging.Logger:
    logger = logging.getLogger("rag_pipeline")
    logger.setLevel(logging.DEBUG)
    
    # Eski loglayıcıları temizle (çift yazdırmayı önler)
    if logger.hasHandlers():
        logger.handlers.clear()

    # Dosyaya her detayı (DEBUG) yaz
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))

    # Ekrana sadece önemlileri (INFO) yaz
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(levelname)-8s | %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False 

    return logger

logger = setup_logging()