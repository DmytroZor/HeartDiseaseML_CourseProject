"""Файл для кнопки Run у PyCharm."""
from pathlib import Path
import subprocess
import sys
if __name__=='__main__':
    subprocess.run([sys.executable,'-m','streamlit','run',str(Path(__file__).with_name('app.py'))],check=True)
